/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Tiling data shared by the MuonBmmScaleAdd host and kernel implementations.
 */
#ifndef MUON_BMM_SCALE_ADD_TILING_DATA_H
#define MUON_BMM_SCALE_ADD_TILING_DATA_H

#include <cstdint>

// Keep the ABI explicit.  The runtime copies this object as an opaque byte
// buffer, therefore every field used by the kernel has a fixed-width type.
#pragma pack(push, 8)
struct alignas(8) MuonBmmScaleAddTilingData {
    // Problem shape.
    uint64_t batch;
    uint64_t m;
    uint64_t n;
    uint64_t k;

    // ASW scheduling.
    uint64_t taskNum;
    uint32_t coreNum;
    uint32_t activeCoreNum;
    uint32_t roundNum;
    uint32_t batchSplit;
    uint32_t mBlockNum;
    uint32_t nBlockNum;

    // Logical tiles.
    uint32_t mTile;
    uint32_t nTile;
    uint32_t kL1Tile;
    uint32_t kL0Tile;

    // Physical alignment values are kept in the ABI even though V1 uses
    // runtime tail masking.  Phase-0 platform validation supplies these.
    uint32_t cubeMAlign;
    uint32_t cubeNAlign;
    uint32_t cubeKAlign;
    uint32_t fixpipeMAlign;
    uint32_t fixpipeNAlign;

    // On-chip buffering.
    uint32_t l0ABufNum;
    uint32_t l0BBufNum;
    uint32_t epilogueBufNum;

    // ASW window and reserved schedule extension.
    uint32_t aswWindowLen;
    uint32_t scheduleReserved;

    // Epilogue mode.  beta is 1.0f for the no-beta key as an ABI placeholder.
    uint32_t hasBeta;
    uint32_t epilogueMode;
    float alpha;
    float beta;
};
#pragma pack(pop)

static_assert(alignof(MuonBmmScaleAddTilingData) == 8, "Muon tiling ABI must be 8-byte aligned");
static_assert(sizeof(MuonBmmScaleAddTilingData) % sizeof(uint64_t) == 0,
              "Muon tiling ABI size must be a multiple of 8");

#endif // MUON_BMM_SCALE_ADD_TILING_DATA_H
