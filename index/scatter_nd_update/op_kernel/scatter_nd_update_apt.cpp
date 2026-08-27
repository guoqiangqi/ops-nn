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
 * \file scatter_nd_update.cpp
 * \brief scatter_nd_update
 */
#include "./arch35/scatter_nd_update_simt.h"
#include "./arch35/scatter_nd_update_simd.h"
#include "./arch35/scatter_nd_update_simd_mask.h"
#include "./arch35/scatter_nd_update_simt_sort.h"
#include "./arch35/scatter_nd_update_deterministic_simd.h"
#include "./arch35/scatter_nd_update_deterministic_simt.h"
#define TILING_KEY_NOT_EXCEED_INT32 100
#define TILING_KEY_EXCEED_INT32 200

static constexpr uint64_t B8 = 1;

template <typename T>
struct GetComputeType {
    using type = typename std::conditional<sizeof(T) == B8, int8_t, T>::type;
};

__aicore__ inline uint64_t GetIndicesElementCount(const ScatterNdUpdateRegBaseTilingData& tilingData)
{
    if (tilingData.sliceSize == 0) {
        return 0;
    }

    uint64_t indicesRowCount = 0;
    if (tilingData.isDeterminstic == 1 || tilingData.isSimdNonDeterminstic == 1 || tilingData.isMask == 1) {
        if (tilingData.isSplitAfterAxis == 1) {
            // Split afterAxis: every core traverses all index rows.
            indicesRowCount = static_cast<uint64_t>((tilingData.indicesLoopSize - 1) * tilingData.indicesFactor +
                                                    tilingData.indiceTailNum);
        } else {
            // Split indices: rebuild the global row count from normal cores and the tail core.
            indicesRowCount = static_cast<uint64_t>((tilingData.usedCoreNumBefore - 1) *
                                                        tilingData.eachCoreIndexCount +
                                                    tilingData.tailCoreIndexCount);
        }
    } else {
        const uint64_t blockDataCount =
            (tilingData.blockNum - 1) * tilingData.blockTilingSize + tilingData.tailBlockTilingSize;
        // SIMT Sort blocks count index rows; ordinary SIMT blocks count update elements.
        indicesRowCount =
            tilingData.isSimtWithSort == 1 ? blockDataCount : blockDataCount / tilingData.sliceSize;
    }
    return indicesRowCount * tilingData.rankSize;
}

__aicore__ inline void PrintTilingControlParams(const ScatterNdUpdateRegBaseTilingData& tilingData, int32_t tilingKey)
{
    AscendC::printf("[ScatterNdUpdate][APT][Control] blockIdx=%u tilingKey=%d\n", GetBlockIdx(), tilingKey);
    AscendC::printf(
        "[ScatterNdUpdate][APT][Control] isMask=%ld isDeterminstic=%ld isDeterminSimt=%ld "
        "isSimdNonDeterminstic=%ld\n",
        tilingData.isMask, tilingData.isDeterminstic, tilingData.isDeterminSimt,
        tilingData.isSimdNonDeterminstic);
    AscendC::printf(
        "[ScatterNdUpdate][APT][Control] isSimtWithSort=%ld isSimdWithSort=%ld isSplitAfterAxis=%ld "
        "isSplitOneLine=%ld IsContiguous=%ld\n",
        tilingData.isSimtWithSort, tilingData.isSimdWithSort, tilingData.isSplitAfterAxis,
        tilingData.isSplitOneLine, tilingData.IsContiguous);
    AscendC::printf(
        "[ScatterNdUpdate][APT][Control] rankSize=%u indexRankSize=%ld sliceSize=%ld afterAxis=%ld\n",
        tilingData.rankSize, tilingData.indexRankSize, static_cast<int64_t>(tilingData.sliceSize),
        tilingData.afterAxis);
    AscendC::printf(
        "[ScatterNdUpdate][APT][Control] outputStorageShapeSize=%ld varInAxis=%ld varStorageInAxis=%ld\n",
        static_cast<int64_t>(tilingData.outputStorageShapeSize), tilingData.varInAxis, tilingData.varStorageInAxis);
    AscendC::printf(
        "[ScatterNdUpdate][APT][Control] blockNum=%ld blockTilingSize=%ld tailBlockTilingSize=%ld "
        "ubTilingSize=%u\n",
        static_cast<int64_t>(tilingData.blockNum), static_cast<int64_t>(tilingData.blockTilingSize),
        static_cast<int64_t>(tilingData.tailBlockTilingSize), tilingData.ubTilingSize);
    AscendC::printf(
        "[ScatterNdUpdate][APT][Control] usedCoreNumBefore=%ld eachCoreIndexCount=%ld "
        "tailCoreIndexCount=%ld indicesFactor=%ld\n",
        tilingData.usedCoreNumBefore, tilingData.eachCoreIndexCount, tilingData.tailCoreIndexCount,
        tilingData.indicesFactor);
    AscendC::printf(
        "[ScatterNdUpdate][APT][Control] indicesLoopSize=%ld indiceTailNum=%ld indicesUbFactor=%ld\n",
        tilingData.indicesLoopSize, tilingData.indiceTailNum, tilingData.indicesUbFactor);
    AscendC::printf(
        "[ScatterNdUpdate][APT][Control] afterAxisFactor=%ld eachCoreAfterAxisCount=%ld "
        "tailCoreAfterAxisCount=%ld\n",
        tilingData.afterAxisFactor, tilingData.eachCoreAfterAxisCount, tilingData.tailCoreAfterAxisCount);
    AscendC::printf(
        "[ScatterNdUpdate][APT][Control] updateLoopSize=%ld updateTailNum=%ld tailUpdateLoopSize=%ld "
        "tailUpdateAxisNum=%ld\n",
        tilingData.updateLoopSize, tilingData.updateTailNum, tilingData.tailUpdateLoopSize,
        tilingData.tailUpdateAxisNum);
    AscendC::printf(
        "[ScatterNdUpdate][APT][Control] calcMaskUsedCoreNum=%d normCoreHandleIdx=%ld tailCoreHandleIdx=%ld\n",
        tilingData.calcMaskUsedCoreNum, tilingData.normCoreHandleIdx, tilingData.tailCoreHandleIdx);
    AscendC::printf(
        "[ScatterNdUpdate][APT][Control] normBlockLoop=%ld normBlockTail=%ld tailBlockLoop=%ld "
        "tailBlockTail=%ld\n",
        tilingData.normBlockLoop, tilingData.normBlockTail, tilingData.tailBlockLoop, tilingData.tailBlockTail);
}

template <typename T>
__aicore__ inline void PrintIndicesAtAptEntry(GM_ADDR indices, const ScatterNdUpdateRegBaseTilingData& tilingData)
{
    AscendC::printf("[ScatterNdUpdate][APT] indicesShapeDimNum=%u\n", tilingData.indicesShapeDimNum);
    const uint32_t printedShapeDimNum = tilingData.indicesShapeDimNum < MAX_SHAPE_RANK
                                            ? tilingData.indicesShapeDimNum
                                            : static_cast<uint32_t>(MAX_SHAPE_RANK);
    for (uint32_t dim = 0; dim < printedShapeDimNum; ++dim) {
        const uint64_t dimSize = tilingData.indicesShape[dim];
        AscendC::printf("[ScatterNdUpdate][APT] indicesShape[%u]=%ld\n", dim, static_cast<int64_t>(dimSize));
    }
    if (tilingData.indicesShapeDimNum > MAX_SHAPE_RANK) {
        AscendC::printf("[ScatterNdUpdate][APT] indicesShape is truncated to %u dimensions\n",
                        static_cast<uint32_t>(MAX_SHAPE_RANK));
    }

    AscendC::printf("[ScatterNdUpdate][APT] indexRankSize=%ld\n", tilingData.indexRankSize);
    const uint64_t indicesElementCount = GetIndicesElementCount(tilingData);
    AscendC::GlobalTensor<T> indicesGm;
    indicesGm.SetGlobalBuffer((__gm__ T*)indices);
    AscendC::printf("[ScatterNdUpdate][APT] indicesElementCount=%ld\n", static_cast<int64_t>(indicesElementCount));
    for (uint64_t i = 0; i < indicesElementCount; ++i) {
        AscendC::printf("[ScatterNdUpdate][APT] i=%ld indices[%ld]=%ld stride[0]=%ld\n", static_cast<int64_t>(i),
                        static_cast<int64_t>(i), static_cast<int64_t>(indicesGm.GetValue(i)),
                        static_cast<int64_t>(tilingData.strideList[0]));
    }
}

using namespace ScatterNdUpdate;

extern "C" __global__ __aicore__ void scatter_nd_update(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR varRef,
                                                        GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ScatterNdUpdateRegBaseTilingData);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using updateType = typename GetComputeType<DTYPE_UPDATES>::type;
    if (GetBlockIdx() == 0) {
        int32_t tilingKey = 0;
        if (TILING_KEY_IS(TILING_KEY_NOT_EXCEED_INT32)) {
            tilingKey = TILING_KEY_NOT_EXCEED_INT32;
        } else if (TILING_KEY_IS(TILING_KEY_EXCEED_INT32)) {
            tilingKey = TILING_KEY_EXCEED_INT32;
        }
        PrintTilingControlParams(tilingData, tilingKey);
        PrintIndicesAtAptEntry<DTYPE_INDICES>(indices, tilingData);
    }
    if (TILING_KEY_IS(TILING_KEY_NOT_EXCEED_INT32)) {
        if (tilingData.isMask == 1) {
            ScatterNdUpdateSimdMask<updateType, DTYPE_INDICES> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt == 1) {
            ScatterNdUpdateDeterministicSimt<updateType, DTYPE_INDICES, uint32_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt != 1) {
            ScatterNdUpdateDeterministicSimd<updateType, DTYPE_INDICES, uint32_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isSimdNonDeterminstic == 1) {
            ScatterNdUpdateSimd<updateType, DTYPE_INDICES> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isSimtWithSort == 1) {
            ScatterNdUpdateSimtSort<updateType, DTYPE_INDICES, uint32_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else {
            ScatterNdUpdateSimt<updateType, DTYPE_INDICES, uint32_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        }
    } else if (TILING_KEY_IS(TILING_KEY_EXCEED_INT32) && tilingData.outputStorageShapeSize < INT32_MAX) {
        // outputStorageShapeSize 在 int32 范围内不需要升精度，使用 DTYPE_INDICES 作为 OFFSET_T
        if (tilingData.isMask == 1) {
            ScatterNdUpdateSimdMask<updateType, DTYPE_INDICES> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isSimdNonDeterminstic == 1) {
            ScatterNdUpdateSimd<updateType, DTYPE_INDICES> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt == 1) {
            ScatterNdUpdateDeterministicSimt<updateType, DTYPE_INDICES, uint64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt != 1) {
            ScatterNdUpdateDeterministicSimd<updateType, DTYPE_INDICES, uint64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isSimtWithSort == 1) {
            ScatterNdUpdateSimtSort<updateType, DTYPE_INDICES, uint64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else {
            ScatterNdUpdateSimt<updateType, DTYPE_INDICES, uint64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        }
    } else if (TILING_KEY_IS(TILING_KEY_EXCEED_INT32)) {
        // outputStorageShapeSize 超出 int32 范围，必须使用 int64_t 作为 OFFSET_T
        if (tilingData.isMask == 1) {
            ScatterNdUpdateSimdMask<updateType, DTYPE_INDICES, int64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isSimdNonDeterminstic == 1) {
            ScatterNdUpdateSimd<updateType, DTYPE_INDICES, int64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt == 1) {
            ScatterNdUpdateDeterministicSimt<updateType, DTYPE_INDICES, uint64_t, int64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt != 1) {
            ScatterNdUpdateDeterministicSimd<updateType, DTYPE_INDICES, uint64_t, int64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isSimtWithSort == 1) {
            ScatterNdUpdateSimtSort<updateType, DTYPE_INDICES, uint64_t, int64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else {
            ScatterNdUpdateSimt<updateType, DTYPE_INDICES, uint64_t, int64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        }
    }
}
