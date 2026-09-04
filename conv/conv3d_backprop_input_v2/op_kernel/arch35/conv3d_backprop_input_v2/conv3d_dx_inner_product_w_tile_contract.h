/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Single source of truth for the InnerProductWTile selector tuples and the
 * compact P9 ABI fields shared by the host planner and device facade.
 */
#ifndef CONV3D_DX_INNER_PRODUCT_W_TILE_CONTRACT_H
#define CONV3D_DX_INNER_PRODUCT_W_TILE_CONTRACT_H

#include <cstddef>
#include <cstdint>

// Keep these values preprocessor-safe: they are consumed by ASCENDC_TPL_*.
#define CONV3D_DX_INNER_PRODUCT_W_TILE_1D_LOAD_B2 2
#define CONV3D_DX_INNER_PRODUCT_W_TILE_1D_KERNEL_SPLIT 0
#define CONV3D_DX_INNER_PRODUCT_W_TILE_1D_GROUP_MODE 0
#define CONV3D_DX_INNER_PRODUCT_W_TILE_1D_IS_BASIC 1
#define CONV3D_DX_INNER_PRODUCT_W_TILE_1D_LOAD_B1 5

#define CONV3D_DX_INNER_PRODUCT_W_TILE_P9_LOAD_B2 4
#define CONV3D_DX_INNER_PRODUCT_W_TILE_P9_KERNEL_SPLIT 0
#define CONV3D_DX_INNER_PRODUCT_W_TILE_P9_GROUP_MODE 0
#define CONV3D_DX_INNER_PRODUCT_W_TILE_P9_IS_BASIC 1
#define CONV3D_DX_INNER_PRODUCT_W_TILE_P9_LOAD_B1 5

namespace Conv3DInnerProductWTileContract {

// Keep the complete set of embedded selector tuples in the neutral contract
// as an executable oracle.  The ASCENDC_TPL_SEL macro below is intentionally
// kept in the Transpose translation unit (the BPI and Transpose key headers
// must not be included together), so the table does not create another
// selector or a second key source.  It gives both host tests and the device
// route a common, compile-time description of the only tuples that may enter
// an embedded policy.
struct EmbeddedSelectorTuple {
    uint8_t loadB2;
    uint8_t kernelSplit;
    uint8_t groupMode;
    bool isBasic;
    uint8_t loadB1;
};

constexpr EmbeddedSelectorTuple kEmbeddedSelectorTuples[] = {
    {CONV3D_DX_INNER_PRODUCT_W_TILE_1D_LOAD_B2,
     CONV3D_DX_INNER_PRODUCT_W_TILE_1D_KERNEL_SPLIT,
     CONV3D_DX_INNER_PRODUCT_W_TILE_1D_GROUP_MODE,
     CONV3D_DX_INNER_PRODUCT_W_TILE_1D_IS_BASIC != 0,
     CONV3D_DX_INNER_PRODUCT_W_TILE_1D_LOAD_B1},
    {CONV3D_DX_INNER_PRODUCT_W_TILE_P9_LOAD_B2,
     CONV3D_DX_INNER_PRODUCT_W_TILE_P9_KERNEL_SPLIT,
     CONV3D_DX_INNER_PRODUCT_W_TILE_P9_GROUP_MODE,
     CONV3D_DX_INNER_PRODUCT_W_TILE_P9_IS_BASIC != 0,
     CONV3D_DX_INNER_PRODUCT_W_TILE_P9_LOAD_B1},
};

constexpr size_t kEmbeddedSelectorTupleCount = sizeof(kEmbeddedSelectorTuples) /
                                                 sizeof(kEmbeddedSelectorTuples[0]);

constexpr bool IsEmbeddedSelectorTuple(uint8_t loadB2, uint8_t kernelSplit, uint8_t groupMode,
                                       bool isBasic, uint8_t loadB1)
{
    for (const auto& tuple : kEmbeddedSelectorTuples) {
        if (tuple.loadB2 == loadB2 && tuple.kernelSplit == kernelSplit && tuple.groupMode == groupMode &&
            tuple.isBasic == isBasic && tuple.loadB1 == loadB1) {
            return true;
        }
    }
    return false;
}

constexpr bool EmbeddedSelectorTuplesAreValid()
{
    if (kEmbeddedSelectorTupleCount != 2U) {
        return false;
    }
    const auto& oneDim = kEmbeddedSelectorTuples[0];
    const auto& polyphase = kEmbeddedSelectorTuples[1];
    return oneDim.isBasic && polyphase.isBasic && oneDim.loadB1 == 5U && polyphase.loadB1 == 5U &&
           oneDim.loadB2 == 2U && polyphase.loadB2 == 4U && oneDim.kernelSplit == 0U &&
           polyphase.kernelSplit == 0U && oneDim.groupMode == 0U && polyphase.groupMode == 0U &&
           oneDim.loadB2 != polyphase.loadB2;
}

static_assert(EmbeddedSelectorTuplesAreValid(),
              "exactly two basic b1=5 embedded selector tuples are supported");

constexpr uint8_t kAbiVersion = 2U;
constexpr uint8_t kBranchS2Preserve = 1U;
constexpr uint8_t kBranchGroupRetile = 2U;
constexpr uint8_t kBranchDenseNzReuse = 3U;
constexpr uint8_t kBranchDenseNzIngress = 4U;
constexpr uint8_t kAllPhaseB1 = 1U;
constexpr uint8_t kOnePhaseB1 = 2U;
constexpr uint8_t kPostBias = 1U;

constexpr uint8_t kOneDimLoadB2 = CONV3D_DX_INNER_PRODUCT_W_TILE_1D_LOAD_B2;
constexpr uint8_t kOneDimKernelSplit = CONV3D_DX_INNER_PRODUCT_W_TILE_1D_KERNEL_SPLIT;
constexpr uint8_t kOneDimGroupMode = CONV3D_DX_INNER_PRODUCT_W_TILE_1D_GROUP_MODE;
constexpr bool kOneDimIsBasic = CONV3D_DX_INNER_PRODUCT_W_TILE_1D_IS_BASIC != 0;
constexpr uint8_t kOneDimLoadB1 = CONV3D_DX_INNER_PRODUCT_W_TILE_1D_LOAD_B1;

constexpr uint8_t kP9LoadB2 = CONV3D_DX_INNER_PRODUCT_W_TILE_P9_LOAD_B2;
constexpr uint8_t kP9KernelSplit = CONV3D_DX_INNER_PRODUCT_W_TILE_P9_KERNEL_SPLIT;
constexpr uint8_t kP9GroupMode = CONV3D_DX_INNER_PRODUCT_W_TILE_P9_GROUP_MODE;
constexpr bool kP9IsBasic = CONV3D_DX_INNER_PRODUCT_W_TILE_P9_IS_BASIC != 0;
constexpr uint8_t kP9LoadB1 = CONV3D_DX_INNER_PRODUCT_W_TILE_P9_LOAD_B1;

// P9 aliases keep the planner code readable while sourcing values from the
// unified contract above.
constexpr uint8_t kLoadB2 = kP9LoadB2;
constexpr uint8_t kKernelSplit = kP9KernelSplit;
constexpr uint8_t kGroupMode = kP9GroupMode;
constexpr uint8_t kLoadB1 = kP9LoadB1;

constexpr uint32_t kReservedCount = 8U;
constexpr uint32_t kReservedAbiIndex = 0U;
constexpr uint32_t kReservedBranchIndex = 1U;
constexpr uint32_t kReservedB1PbufferIndex = 2U;
constexpr uint32_t kReservedPostBiasIndex = 3U;

constexpr uint64_t EncodeTilingKey(uint8_t loadB2, uint8_t kernelSplit, uint8_t groupMode,
                                   bool isBasic, uint8_t loadB1)
{
    return static_cast<uint64_t>(loadB2) | (static_cast<uint64_t>(kernelSplit) << 8U) |
           (static_cast<uint64_t>(groupMode) << 16U) |
           (static_cast<uint64_t>(isBasic ? 1U : 0U) << 24U) |
           (static_cast<uint64_t>(loadB1) << 25U);
}

constexpr uint64_t kOneDimRawTilingKey = 184549378ULL; // 0x0B000002
constexpr uint64_t kP9RawTilingKey = 184549380ULL;     // 0x0B000004
constexpr uint64_t kRawTilingKey = kP9RawTilingKey;

static_assert(EncodeTilingKey(kOneDimLoadB2, kOneDimKernelSplit, kOneDimGroupMode,
                              kOneDimIsBasic, kOneDimLoadB1) == kOneDimRawTilingKey,
              "1-D tuple and raw tiling key must remain self-consistent");
static_assert(EncodeTilingKey(kP9LoadB2, kP9KernelSplit, kP9GroupMode, kP9IsBasic, kP9LoadB1) ==
                  kP9RawTilingKey,
              "P9 tuple and raw tiling key must remain self-consistent");

} // namespace Conv3DInnerProductWTileContract

#endif // CONV3D_DX_INNER_PRODUCT_W_TILE_CONTRACT_H
