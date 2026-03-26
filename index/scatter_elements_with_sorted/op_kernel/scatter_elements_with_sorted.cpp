/**
 * \file scatter_elements_with_sorted_arch35.cpp
 * \brief ScatterElementsWithSorted kernel entry (arch35 architecture)
 *
 * Template dispatch based on schMode (data type):
 *   0=float, 1=half, 2=int32, 3=int64, 4=bfloat16, 5=int16, 6=int8, 7=uint8
 *
 * Core algorithm logic is shared with arch32 via the same class template.
 * arch35 benefits from larger UB (256KB vs 192KB), reducing batch iterations.
 */

#include "arch35/scatter_elements_with_sorted.h"

enum class ScatterTilingKey : uint32_t {
    TILING_KEY_FLOAT    = 0,
    TILING_KEY_HALF     = 1,
    TILING_KEY_INT32    = 2,
    TILING_KEY_INT64    = 3,
    TILING_KEY_BFLOAT16 = 4,
    TILING_KEY_INT16    = 5,
    TILING_KEY_INT8     = 6,
    TILING_KEY_UINT8    = 7,
};

template <uint32_t schMode>
__global__ __aicore__ void scatter_elements_with_sorted(
    GM_ADDR data, GM_ADDR sortedIndices, GM_ADDR sortedUpdates,
    GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ScatterElementsWithSortedTilingData);
    GET_TILING_DATA_WITH_STRUCT(ScatterElementsWithSortedTilingData, tilingData, tiling);

    if constexpr (schMode == static_cast<uint32_t>(ScatterTilingKey::TILING_KEY_FLOAT)) {
        NsScatterElemSorted::ScatterElementsWithSorted<float> op;
        op.Init(data, sortedIndices, sortedUpdates, output, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ScatterTilingKey::TILING_KEY_HALF)) {
        NsScatterElemSorted::ScatterElementsWithSorted<half> op;
        op.Init(data, sortedIndices, sortedUpdates, output, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ScatterTilingKey::TILING_KEY_INT32)) {
        NsScatterElemSorted::ScatterElementsWithSorted<int32_t> op;
        op.Init(data, sortedIndices, sortedUpdates, output, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ScatterTilingKey::TILING_KEY_INT64)) {
        NsScatterElemSorted::ScatterElementsWithSorted<int64_t> op;
        op.Init(data, sortedIndices, sortedUpdates, output, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ScatterTilingKey::TILING_KEY_BFLOAT16)) {
        NsScatterElemSorted::ScatterElementsWithSorted<bfloat16_t> op;
        op.Init(data, sortedIndices, sortedUpdates, output, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ScatterTilingKey::TILING_KEY_INT16)) {
        NsScatterElemSorted::ScatterElementsWithSorted<int16_t> op;
        op.Init(data, sortedIndices, sortedUpdates, output, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ScatterTilingKey::TILING_KEY_INT8)) {
        NsScatterElemSorted::ScatterElementsWithSorted<int8_t> op;
        op.Init(data, sortedIndices, sortedUpdates, output, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ScatterTilingKey::TILING_KEY_UINT8)) {
        NsScatterElemSorted::ScatterElementsWithSorted<uint8_t> op;
        op.Init(data, sortedIndices, sortedUpdates, output, &tilingData);
        op.Process();
    }
}
