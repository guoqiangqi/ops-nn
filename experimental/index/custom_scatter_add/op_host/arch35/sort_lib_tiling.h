/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * \file sort_lib_tiling.h
 * \brief SortLib public Tiling API — the only host-side header an external operator needs.
 *        Include this header and call SortTilingCompute() for workspace sizing and core scheduling.
 *
 * \public
 */

#ifndef SORT_LIB_TILING_H
#define SORT_LIB_TILING_H

#include "tiling/tiling_api.h"
#include <cstdint>
#include <limits>
#include <vector>

namespace SortLib {

constexpr uint32_t DCACHE_SIZE = 32 * 1024;
constexpr uint32_t BIN_NUM = 256;

inline bool IsInt32Safe(int64_t totalElements)
{
    return totalElements <= (1LL << 30);
}

struct SortParams {
    uint32_t numTileData       = 0;
    uint32_t tileCount         = 0;
    uint32_t activeCores       = 0;
    uint32_t tmpUbSize         = 0;
    int64_t  totalElements     = 0;
    uint32_t isSingleCore      = 0;
};

struct SortTilingResult : SortParams {
    uint32_t coreNumNeed     = 0;
    int64_t  workspaceBytes  = 0;
};

// ── internal helpers ──
inline int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
inline int64_t AlignUp(int64_t value, int64_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

inline void SetSortTmpSize(uint32_t tileData, uint32_t& tmpUbSize)
{
    int64_t realLen = static_cast<int64_t>(tileData);
    std::vector<int64_t> shapeVec = { realLen };
    ge::Shape srcShape(shapeVec);
    AscendC::SortConfig config;
    config.type = AscendC::SortType::RADIX_SORT;
    config.isDescend = false;
    config.hasSrcIndex = false;
    config.hasDstIndex = true;
    uint32_t maxValue = 0, minValue = 0;
    AscendC::GetSortMaxMinTmpSize(srcShape, ge::DT_UINT8, ge::DT_UINT32,
                                  false, config, maxValue, minValue);
    tmpUbSize = maxValue;
}

// 单核 AscendC::Sort 的临时 UB 空间（按真实 value dtype 计算，而非 uint8 字节视图）。
inline void SetSortSingleCoreTmpSize(uint32_t n, ge::DataType valueType, uint32_t& tmpUbSize)
{
    int64_t realLen = static_cast<int64_t>(n);
    std::vector<int64_t> shapeVec = { realLen };
    ge::Shape srcShape(shapeVec);
    AscendC::SortConfig config;
    config.type = AscendC::SortType::RADIX_SORT;
    config.isDescend = false;
    config.hasSrcIndex = false;
    config.hasDstIndex = true;
    uint32_t maxValue = 0, minValue = 0;
    AscendC::GetSortMaxMinTmpSize(srcShape, valueType, ge::DT_UINT32,
                                  false, config, maxValue, minValue);
    tmpUbSize = maxValue;
}

inline uint32_t ComputeRemainUb(uint32_t usableUb, uint32_t tileData,
                                uint32_t ubExtra, uint32_t tileFactor)
{
    return usableUb - (ubExtra + tileFactor * tileData);
}

inline void AdjTmpUb(uint32_t usableUb, uint32_t tileData, uint32_t ubExtra,
                     uint32_t tileFactor, uint32_t blockUbSize, uint32_t& tmpUbSize)
{
    uint32_t remainUb = ComputeRemainUb(usableUb, tileData, ubExtra, tileFactor) - tmpUbSize;
    remainUb = remainUb > blockUbSize ? (remainUb - blockUbSize) : 0U;
    uint32_t alignUb = (remainUb / blockUbSize) * blockUbSize;
    tmpUbSize = tmpUbSize + alignUb;
}

inline uint32_t ComputeTileData(uint32_t usableUb,
    const uint32_t dtypeSize, const uint32_t indexSize, const uint32_t blockUbSize,
    uint32_t& tmpUbSize)
{
    uint32_t ubExtra = BIN_NUM * (indexSize + static_cast<uint32_t>(sizeof(uint16_t)) +
                                  static_cast<uint32_t>(sizeof(uint16_t)) + indexSize + indexSize);
    uint32_t tileFactor = dtypeSize + indexSize + static_cast<uint32_t>(sizeof(uint32_t)) +
                          static_cast<uint32_t>(sizeof(uint8_t)) + static_cast<uint32_t>(sizeof(uint8_t));

    uint32_t tileData = (usableUb - ubExtra) / tileFactor;
    tileData = (tileData / BIN_NUM) * BIN_NUM;

    uint32_t remainUb = ComputeRemainUb(usableUb, tileData, ubExtra, tileFactor);
    SetSortTmpSize(tileData, tmpUbSize);

    while (tmpUbSize > remainUb) {
        tileData = tileData - BIN_NUM;
        if (tileData == 0) { return 0; }
        remainUb = ComputeRemainUb(usableUb, tileData, ubExtra, tileFactor);
        SetSortTmpSize(tileData, tmpUbSize);
    }

    AdjTmpUb(usableUb, tileData, ubExtra, tileFactor, blockUbSize, tmpUbSize);
    return tileData;
}

inline SortTilingResult SortTilingCompute(
    int64_t  totalElements,
    int64_t  coreCount,
    uint64_t ubTotalBytes,
    uint32_t dtypeSize,
    uint32_t indexSize,
    bool     isInt32Safe,
    ge::DataType valueType,
    uint32_t dcacheSize = DCACHE_SIZE)
{
    SortTilingResult r;

    if (totalElements == 0) {
        r.numTileData    = 1;
        r.tileCount = 1;
        r.activeCores = 1;
        r.coreNumNeed    = 1;
        r.tmpUbSize      = 4096;
        r.totalElements    = 0;
        return r;
    }

    uint32_t blockUbSize = 32U;
    uint32_t usableUb = static_cast<uint32_t>(ubTotalBytes - dcacheSize);

    // ============================================================
    //  单核快路径：小 N（tileCount==1）时直接用 AscendC::Sort(RADIX_SORT)，
    //  0 次 SyncAll、0 GM workspace，避免多核 LSD radix sort 的固定开销。
    // ============================================================
    if (totalElements > 0 &&
        static_cast<uint64_t>(totalElements) <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        uint32_t n = static_cast<uint32_t>(totalElements);
        uint32_t xUbSize = static_cast<uint32_t>(
            AlignUp(static_cast<int64_t>(n) * dtypeSize, static_cast<int64_t>(blockUbSize)));
        // Sort 不带 srcIndex 时 dstIndex 固定 uint32；int64 index 时先写 uint32 到后半段再 Cast 为 int64，
        // 故索引缓冲为 uint32 结果缓冲的 1 倍(int32 index)或 2 倍(int64 index)。
        uint32_t idxUbSize32 = static_cast<uint32_t>(
            AlignUp(static_cast<int64_t>(n) * 4, static_cast<int64_t>(blockUbSize)));
        uint32_t idxTotalUb = (indexSize == 8) ? (2U * idxUbSize32) : idxUbSize32;
        uint32_t scTmpUb = 0;
        SetSortSingleCoreTmpSize(n, valueType, scTmpUb);
        if (2ULL * xUbSize + idxTotalUb + scTmpUb <= static_cast<uint64_t>(usableUb)) {
            r.isSingleCore   = 1;
            r.numTileData    = n;
            r.tileCount      = 1;
            r.activeCores    = 1;
            r.coreNumNeed    = 1;
            r.tmpUbSize      = scTmpUb;
            r.workspaceBytes = 0;
            r.totalElements  = totalElements;
            return r;
        }
    }

    bool use64BitCounters = !isInt32Safe;
    uint32_t counterSize = use64BitCounters ? 8U : 4U;
    uint32_t radixRounds = dtypeSize;          // radix sort passes: sizeof(ValT) per round

    uint32_t tmpUbSize = 0;
    uint32_t numTileData = ComputeTileData(usableUb, dtypeSize, indexSize, blockUbSize, tmpUbSize);
    if (numTileData == 0) {
        numTileData = use64BitCounters ? 1024U : 2048U;
        SetSortTmpSize(numTileData, tmpUbSize);
    }

    uint32_t tileCount = static_cast<uint32_t>(
        CeilDiv(totalElements, static_cast<int64_t>(numTileData)));
    uint32_t activeCores = static_cast<uint32_t>(
        (coreCount < tileCount) ? coreCount : tileCount);

    // ============================================================
    //  Workspace 布局（与 kernel Init 中 SetGlobalBuffer 调用顺序一致）
    // ============================================================
    //
    // ┌─ (wkBase) ───────────────────────────────────────────────┐
    // │ [0] exclusiveBinsGmWk_                                     │
    // │     每个 core 的 256 bin 前缀和累加器                       │
    // │     Size: 256 × radixRounds × counterSize 字节               │
    // │     读写: CountT (SimtGlobalOffset / CopyOutGm)            │
    // ├───────────────────────────────────────────────────────────┤
    // │ [1] globalHistGmWk_                                        │
    // │     radixRounds 轮 × 256 bin × tileCount 的全局直方图       │
    // │     Size: radixRounds × 256 × tileCount × counterSize 字节  │
    // │     读写: CountT (CopyUbToGm / CopyGmToUb)                 │
    // ├───────────────────────────────────────────────────────────┤
    // │ [2] outIdxDbWK_                                             │
    // │     索引 DoubleBuffer 工作区，存中间轮索引                    │
    // │     Size: totalElements × counterSize 字节                    │
    // │     写: Scatter 决定实际宽度    读: uint32_t (CopyGmToUb)    │
    // ├───────────────────────────────────────────────────────────┤
    // │ [3] histTileGmWk_ + histCumsumTileGmWk_                     │
    // │     各 tileCount × 256 bin，uint16_t 本地直方图/前缀和        │
    // │     Size: tileCount × 256 × sizeof(uint16_t) × 2            │
    // │     读写: uint16_t                                          │
    // ├───────────────────────────────────────────────────────────┤
    // │ [4] xB8GmWk_                                                │
    // │     字节视图排序键缓存 (DeInterleave 输出)                    │
    // │     Size: tileCount × numTileData × sizeof(uint8_t)         │
    // │     读写: uint8_t                                           │
    // ├───────────────────────────────────────────────────────────┤
    // │ [5] outValueDbWK_                                           │
    // │     值 DoubleBuffer 工作区                                    │
    // │     Size: totalElements × sizeof(ValT) (对齐后)              │
    // │     读写: ValT                                               │
    // └─ (wkEnd) ───────────────────────────────────────────────┘

    int64_t ws = 0;
    ws += AlignUp(static_cast<int64_t>(BIN_NUM) * radixRounds * counterSize, blockUbSize);   // [0]
    ws += AlignUp(static_cast<int64_t>(BIN_NUM) * tileCount * radixRounds * counterSize,  // [1]
                  blockUbSize);
    ws += AlignUp(totalElements * static_cast<int64_t>(counterSize), blockUbSize);                   // [2]
    ws += AlignUp(static_cast<int64_t>(tileCount) * BIN_NUM * sizeof(uint16_t) * 2, blockUbSize);    // [3]
    ws += AlignUp(static_cast<int64_t>(tileCount) * numTileData, blockUbSize);                       // [4]
    ws += AlignUp(totalElements * static_cast<int64_t>(dtypeSize), blockUbSize);                     // [5]
    r.workspaceBytes = AlignUp(ws, static_cast<int64_t>(128));

    r.numTileData       = numTileData;
    r.tileCount    = tileCount;
    r.activeCores   = activeCores;
    r.coreNumNeed       = activeCores;
    r.tmpUbSize         = tmpUbSize;
    r.totalElements       = totalElements;

    return r;
}

} // namespace SortLib

#endif
