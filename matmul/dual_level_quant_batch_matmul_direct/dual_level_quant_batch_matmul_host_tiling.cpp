/**
 * dual_level_quant_batch_matmul_host_tiling.cpp
 *
 * Standalone host-side tiling for dual_level_quant_batch_matmul.
 * Adaptive Sliding Window (ASW) algorithm extracted from registry-invoke framework.
 *
 * Framework replacements:
 *   - gert::TilingContext -> PlatformAscendCManager::GetInstance()
 *   - OP_LOGE/OP_LOGI/OP_LOGD -> printf
 *   - ge::DataType -> hardcoded for MxFP4 (the only supported dtype)
 *
 * Math logic: ZERO MODIFICATION from original.
 */

#include "dual_level_quant_batch_matmul_host_tiling.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include "platform/platform_ascendc.h"

// ============================================================================
// Math helpers (equivalent to Ops::Base:: from SDK util/math_util.h)
// ============================================================================
namespace {

template <typename T>
T CeilDiv(T a, T b)
{
    using Wide = typename std::conditional<sizeof(T) <= 2, uint32_t, uint64_t>::type;
    return static_cast<T>((static_cast<Wide>(a) + static_cast<Wide>(b) - 1) / static_cast<Wide>(b));
}

template <typename T>
T CeilAlign(T a, T b)
{
    using Wide = typename std::conditional<sizeof(T) <= 2, uint32_t, uint64_t>::type;
    return static_cast<T>((static_cast<Wide>(a) + static_cast<Wide>(b) - 1) / static_cast<Wide>(b) * static_cast<Wide>(b));
}

template <typename T>
T FloorAlign(T a, T b)
{
    return a / b * b;
}

// MxFP4 data type size helpers (replaces ge::GetSizeByDataType / GetShapeWithDataType)
// MxFP4 is 4-bit, so byte size = shape / 2, and shape-in-bytes = shape * 2
constexpr uint64_t MxFP4ByteSize(uint64_t shape)
{
    return (shape + 1) >> 1;
}

constexpr uint64_t MxFP4ShapeInBytes(uint64_t size)
{
    return size + size;
}

// ============================================================================
// Platform info
// ============================================================================
struct CompileInfo {
    uint64_t ubSize = 0;
    uint64_t l1Size = 0;
    uint64_t l0cSize = 0;
    uint64_t l0aSize = 0;
    uint64_t l0bSize = 0;
    uint32_t aivNum = 0;
    uint32_t aicNum = 0;
};

CompileInfo GetCompileInfo()
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    CompileInfo info;
    info.aicNum = ascendcPlatform->GetCoreNumAic();
    info.aivNum = ascendcPlatform->GetCoreNumAiv();
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, info.ubSize);
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L1, info.l1Size);
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, info.l0cSize);
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, info.l0aSize);
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, info.l0bSize);
    return info;
}

// ============================================================================
// Constants (from original tiling source, zero modification)
// ============================================================================
constexpr uint64_t CUBE_BLOCK = 16;
constexpr uint64_t L1_ALIGN_SIZE = 32;
constexpr uint64_t L2_ALIGN_SIZE = 128;
constexpr uint64_t MICROSCALE_GROUP_SIZE = 32;
constexpr uint64_t MXFP_MULTI_BASE_SIZE = 2;
constexpr uint64_t MXFP_DIVISOR_SIZE = MICROSCALE_GROUP_SIZE * MXFP_MULTI_BASE_SIZE;
constexpr uint64_t L0_SPLIT_NUM = 2;
constexpr uint64_t BASEM_BASEN_RATIO = 2;
constexpr uint32_t DOUBLE_CORE_NUM = 2;
constexpr uint32_t CORE_NUM_HALF = 2;
constexpr uint32_t DB_SIZE = 2;
constexpr uint64_t WINDOW_LEN = 4;
constexpr uint64_t MTE2_CACHELINE_SIZE = 256;
constexpr uint64_t LOAD_BALANCE_THRESHOLD = 1792;
constexpr uint64_t BASEK_LIMIT = 4095;

constexpr uint32_t BASIC_BLOCK_SIZE_16 = 16;
constexpr uint32_t BASIC_BLOCK_SIZE_32 = 32;
constexpr uint32_t BASIC_BLOCK_SIZE_128 = 128;
constexpr uint32_t BASIC_BLOCK_SIZE_256 = 256;
constexpr uint32_t BASIC_BLOCK_SIZE_512 = 512;
constexpr uint32_t BASIC_BLOCK_SIZE_1024 = 1024;

// ============================================================================
// Adaptive Sliding Window tiling structures
// ============================================================================
struct AdaptiveSlidingWindow {
    uint64_t baseM = 0;
    uint64_t baseN = 0;
    uint64_t baseK = 0;
    uint64_t mBlockCnt = 0;
    uint64_t nBlockCnt = 0;
    uint64_t totalBlockCnt = 0;
    uint64_t mTail = 0;
    uint64_t nTail = 0;
    uint64_t singleWinM = 0;
    uint64_t singleWinN = 0;
    uint64_t totalWinCnt = 0;
    uint64_t tailWinBlockCnt = 0;
    uint64_t mTailTile = 1;
    uint64_t nTailTile = 1;
    uint64_t mBaseTailSplitCnt = 1;
    uint64_t nBaseTailSplitCnt = 1;
    uint64_t mTailMain = 0;
    uint64_t nTailMain = 0;
    bool useTailWinLogic = true;
};

// ============================================================================
// Core ASW algorithm (zero modification from original)
// ============================================================================

// GetShapeWithDataType for MxFP4: shape -> shape*2 (bytes -> elements)
uint64_t GetShapeWithDataType(uint64_t size)
{
    return MxFP4ShapeInBytes(size);
}

// GetSizeWithDataType for MxFP4: elements -> bytes
uint64_t GetSizeWithDataType(uint64_t shape)
{
    return MxFP4ByteSize(shape);
}

template <typename F>
void AdjustMNCoreRatio(
    uint64_t& xCore, uint64_t& yCore, uint64_t& baseX, uint64_t& baseY,
    uint64_t baseAlignNum, uint64_t aicNum, F&& updateFunc)
{
    while (baseX >= baseY * BASEM_BASEN_RATIO && xCore < aicNum / CORE_NUM_HALF && baseX != baseAlignNum) {
        xCore = xCore * DOUBLE_CORE_NUM;
        yCore = aicNum / xCore;
        updateFunc();
    }
}

bool CalcBasicBlock(AdaptiveSlidingWindow& asw, uint64_t mSize, uint64_t nSize, uint64_t kSize,
                     bool transA, bool transB, const CompileInfo& ci);
void AdjustBasicBlock(AdaptiveSlidingWindow& asw, uint64_t mSize, uint64_t nSize, uint64_t kSize,
                       bool transA, bool transB, const CompileInfo& ci);
void CalcTailBasicBlock(AdaptiveSlidingWindow& asw, uint64_t nSize, bool transB, const CompileInfo& ci);
bool OptimizeEdgeBasicBlock(AdaptiveSlidingWindow& asw, uint64_t mSize, uint64_t kSize, uint64_t nSize,
                             bool transA, bool transB, const CompileInfo& ci);
bool GetOuterMAxisTailCnt(AdaptiveSlidingWindow& asw, uint64_t mSize, uint64_t& baseTailSplitCnt, uint64_t& tailMain);
bool GetOuterNAxisTailCnt(AdaptiveSlidingWindow& asw, uint64_t mSize, uint64_t nSize, uint64_t& baseTailSplitCnt,
                           uint64_t& tailMain, const CompileInfo& ci);
uint64_t CalculateCurrentPerf(AdaptiveSlidingWindow& asw, uint64_t nSize, uint64_t mergeLen, uint64_t nTail,
                                uint64_t mCnt, uint64_t nCnt, uint64_t& newTailMain, const CompileInfo& ci);

bool CalcBasicBlock(AdaptiveSlidingWindow& asw, uint64_t mSize, uint64_t nSize, uint64_t kSize,
                     bool transA, bool transB, const CompileInfo& ci)
{
    // baseM=256, baseN=256, baseK=512
    asw.baseM = std::min(mSize, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
    asw.baseM = CeilAlign(asw.baseM, GetShapeWithDataType(L1_ALIGN_SIZE));
    asw.baseN = std::min(nSize, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
    asw.baseN = CeilAlign(asw.baseN, CUBE_BLOCK);
    asw.baseK = CeilAlign(std::min(kSize, static_cast<uint64_t>(BASIC_BLOCK_SIZE_512)), MXFP_DIVISOR_SIZE);

    uint64_t oriBlock = CeilDiv(mSize, asw.baseM) * CeilDiv(nSize, asw.baseN);
    bool isSmallBlock = oriBlock < ci.aicNum;
    if (isSmallBlock) {
        AdjustBasicBlock(asw, mSize, nSize, kSize, transA, transB, ci);
    }
    return true;
}

void AdjustBasicBlock(AdaptiveSlidingWindow& asw, uint64_t mSize, uint64_t nSize, uint64_t kSize,
                       bool transA, bool transB, const CompileInfo& ci)
{
    uint64_t baseMAlignNum = transA ? GetShapeWithDataType(L2_ALIGN_SIZE) : CUBE_BLOCK;
    uint64_t baseNAlignNum = transB ? CUBE_BLOCK : GetShapeWithDataType(L2_ALIGN_SIZE);
    uint64_t baseKAlignNum = (transA && !transB) ?
                                 GetShapeWithDataType(BASIC_BLOCK_SIZE_32) :
                                 GetShapeWithDataType(L2_ALIGN_SIZE);
    uint64_t mMaxtile = CeilDiv(mSize, baseMAlignNum);
    uint64_t nMaxtile = CeilDiv(nSize, baseNAlignNum);
    uint64_t tempBaseM = asw.baseM;
    uint64_t tempBaseN = asw.baseN;
    if (mMaxtile * nMaxtile >= ci.aicNum || (!transA && transB)) {
        uint64_t mCore = CeilDiv(mSize, asw.baseM);
        uint64_t nCore = CeilDiv(nSize, asw.baseN);
        if (mMaxtile < nMaxtile || (mMaxtile == nMaxtile && baseNAlignNum == CUBE_BLOCK)) {
            tempBaseM = CeilAlign(CeilDiv(mSize, mCore), baseMAlignNum);
            mCore = CeilDiv(mSize, tempBaseM);
            nCore = ci.aicNum / mCore;
            tempBaseN = CeilAlign(CeilDiv(nSize, nCore), baseNAlignNum);
        } else {
            tempBaseN = CeilAlign(CeilDiv(nSize, nCore), baseNAlignNum);
            nCore = CeilDiv(nSize, tempBaseN);
            mCore = ci.aicNum / nCore;
            tempBaseM = CeilAlign(CeilDiv(mSize, mCore), baseMAlignNum);
        }

        auto updateFunc = [&tempBaseM, &tempBaseN, &mCore, &nCore, baseMAlignNum, baseNAlignNum, mSize, nSize]() {
            tempBaseM = CeilAlign(CeilDiv(mSize, mCore), baseMAlignNum);
            tempBaseN = CeilAlign(CeilDiv(nSize, nCore), baseNAlignNum);
            mCore = CeilDiv(mSize, tempBaseM);
            nCore = CeilDiv(nSize, tempBaseN);
        };
        AdjustMNCoreRatio(
            nCore, mCore, tempBaseN, tempBaseM, baseNAlignNum, static_cast<uint64_t>(ci.aicNum), updateFunc);
        AdjustMNCoreRatio(
            mCore, nCore, tempBaseM, tempBaseN, baseMAlignNum, static_cast<uint64_t>(ci.aicNum), updateFunc);

        uint64_t kValueAlign = CeilAlign(kSize, baseKAlignNum);
        uint64_t kValueMax = GetShapeWithDataType(ci.l0aSize / DB_SIZE) /
                             std::max(tempBaseM, tempBaseN) / L0_SPLIT_NUM;
        if (kValueMax >= baseKAlignNum) {
            asw.baseM = tempBaseM;
            asw.baseN = tempBaseN;
            kValueMax = FloorAlign(kValueMax, baseKAlignNum);
            asw.baseK = std::min(kValueAlign, kValueMax);
            asw.baseK = asw.baseK > BASEK_LIMIT ? asw.baseK / CORE_NUM_HALF : asw.baseK;
            asw.useTailWinLogic = false;
        }
    }
}

uint32_t CalUsedCoreNum(const AdaptiveSlidingWindow& asw, uint32_t mTile, uint32_t nTile)
{
    return mTile * nTile * static_cast<uint32_t>(asw.tailWinBlockCnt);
}

bool IsInvalidWeightNzTailSplit(const AdaptiveSlidingWindow& asw, uint64_t nSize, bool transB,
                                 uint64_t splitCnt, bool isPreSplit)
{
    // x2 format is always FRACTAL_NZ for this operator
    if (((isPreSplit && asw.mTail >= asw.nTail) ||
         (!isPreSplit && asw.mTail < asw.nTail))) {
        return false;
    }
    uint64_t tailN = asw.baseN / splitCnt;
    return tailN % GetShapeWithDataType(L1_ALIGN_SIZE) != 0;
}

void CalcTailBasicBlock(AdaptiveSlidingWindow& asw, uint64_t nSize, bool transB, const CompileInfo& ci)
{
    if (asw.tailWinBlockCnt == 0UL) {
        return;
    }

    uint64_t mTile = 1UL;
    uint64_t nTile = 1UL;
    auto& preSplitValid = asw.mTail >= asw.nTail ? mTile : nTile;
    auto& secSplitValid = asw.mTail >= asw.nTail ? nTile : mTile;

    uint64_t preSplit = 1UL;
    uint64_t secSplit = 1UL;
    while (CalUsedCoreNum(asw, preSplit + 1, secSplit) <= ci.aicNum) {
        preSplit += 1UL;
        if (!IsInvalidWeightNzTailSplit(asw, nSize, transB, preSplit, true)) {
            preSplitValid = preSplit;
        }

        if (CalUsedCoreNum(asw, preSplit, secSplit + 1) <= ci.aicNum) {
            secSplit += 1UL;
            if (!IsInvalidWeightNzTailSplit(asw, nSize, transB, secSplit, false)) {
                secSplitValid = secSplit;
            }
        }
    }
    asw.mTailTile = mTile;
    asw.nTailTile = nTile;
}

uint32_t CalBlockDim(const AdaptiveSlidingWindow& asw, const CompileInfo& ci)
{
    if (asw.totalWinCnt > 1UL || asw.tailWinBlockCnt == 0UL) {
        return ci.aicNum;
    }
    return static_cast<uint32_t>(asw.tailWinBlockCnt * asw.mTailTile * asw.nTailTile);
}

bool GetOuterMAxisTailCnt(AdaptiveSlidingWindow& asw, uint64_t mSize, uint64_t& baseTailSplitCnt, uint64_t& tailMain)
{
    if (mSize == 0UL) {
        printf("ERROR: mSize cannot be 0\n");
        return false;
    }
    uint64_t mCnt = CeilDiv(mSize, asw.baseM);
    uint64_t mTailSize = mSize % asw.baseM;
    uint64_t baseTailCntMax = std::min((asw.baseM - mTailSize) / BASIC_BLOCK_SIZE_16, mCnt);
    uint64_t windowSize = std::min(WINDOW_LEN, mCnt);
    uint64_t mainWindowNum = mCnt / windowSize - 1UL;
    uint64_t perfRes = (mainWindowNum + 1UL) * asw.baseM;
    uint64_t mergeWindowNum = 1UL;

    for (uint64_t mergeLen = windowSize - 1UL; mergeLen < baseTailCntMax;
         mergeLen += windowSize, ++mergeWindowNum) {
        uint64_t newTailMain = CeilAlign(
            CeilDiv((mergeLen * asw.baseM + mTailSize), mergeLen + 1UL),
            static_cast<uint64_t>(BASIC_BLOCK_SIZE_16));
        if (mainWindowNum + 1UL < mergeWindowNum) {
            printf("ERROR: Subtraction underflow in GetOuterMAxisTailCnt\n");
            return false;
        }
        uint64_t curPerf = (mainWindowNum + 1UL - mergeWindowNum) * asw.baseM + mergeWindowNum * newTailMain;
        if (curPerf <= perfRes) {
            perfRes = curPerf;
            tailMain = newTailMain;
            baseTailSplitCnt = mergeLen + 1UL;
        }
    }
    return true;
}

uint64_t CalculateCurrentPerf(AdaptiveSlidingWindow& asw, uint64_t nSize, uint64_t mergeLen, uint64_t nTail,
                                uint64_t mCnt, uint64_t nCnt, uint64_t& newTailMain, const CompileInfo& ci)
{
    uint64_t totalWindows = CeilDiv(nCnt * mCnt, static_cast<uint64_t>(ci.aicNum));
    newTailMain = CeilAlign(
        CeilDiv((mergeLen * asw.baseN + nTail), mergeLen + 1UL),
        static_cast<uint64_t>(BASIC_BLOCK_SIZE_16));
    if (asw.baseN < newTailMain) {
        return static_cast<uint64_t>(-1);
    }
    uint64_t newTailLast = mergeLen * (asw.baseN - newTailMain) + nTail;
    uint64_t newMainRound = 0UL;
    uint64_t newTailRound = 0UL;

    if (mergeLen < nCnt - 1UL) {
        newMainRound = CeilDiv(
            (nCnt - 1UL - mergeLen) * mCnt + (mergeLen + 1UL) * mCnt % ci.aicNum,
            static_cast<uint64_t>(ci.aicNum));
    }
    if (mergeLen > 0UL) {
        if (totalWindows < newMainRound) {
            return static_cast<uint64_t>(-1);
        }
        newTailRound = std::min(
            CeilDiv(mergeLen * mCnt + mCnt % ci.aicNum, static_cast<uint64_t>(ci.aicNum)),
            totalWindows - newMainRound);
    }

    if (totalWindows < newMainRound + newTailRound) {
        return static_cast<uint64_t>(-1);
    }
    return newMainRound * asw.baseN + newTailRound * newTailMain +
           (totalWindows - newMainRound - newTailRound) * newTailLast;
}

bool GetOuterNAxisTailCnt(AdaptiveSlidingWindow& asw, uint64_t mSize, uint64_t nSize, uint64_t& baseTailSplitCnt,
                           uint64_t& tailMain, const CompileInfo& ci)
{
    uint64_t baseN = asw.baseN;
    uint64_t nCnt = CeilDiv(nSize, baseN);
    uint64_t mCnt = CeilDiv(mSize, asw.baseM);
    uint64_t nTail = nSize % baseN;
    uint64_t totalWindows = CeilDiv(nCnt * mCnt, static_cast<uint64_t>(ci.aicNum));

    if (nCnt == 0UL) {
        printf("ERROR: nCnt is 0\n");
        return false;
    }
    uint64_t mainWindows =
        CeilDiv((nCnt - 1UL) * mCnt + mCnt % ci.aicNum, static_cast<uint64_t>(ci.aicNum));

    if (ci.aicNum == 0UL) {
        printf("ERROR: aicNum is 0\n");
        return false;
    }
    if (nCnt * mCnt <= ci.aicNum ||
        (mCnt % ci.aicNum == 0UL && (nCnt % WINDOW_LEN == 0UL || WINDOW_LEN % nCnt == 0UL))) {
        mainWindows = totalWindows;
    }
    if (totalWindows < mainWindows) {
        printf("ERROR: totalWindows < mainWindows\n");
        return false;
    }
    uint64_t tailWindows = totalWindows - mainWindows;
    uint64_t perfRes = mainWindows * baseN + tailWindows * nTail;

    uint64_t baseTailCntMax = std::min((baseN - nTail) / BASIC_BLOCK_SIZE_16, nCnt);
    for (uint64_t mergeLen = 1UL; mergeLen < baseTailCntMax; ++mergeLen) {
        uint64_t newTailMain = 0UL;
        uint64_t curPerf = CalculateCurrentPerf(asw, nSize, mergeLen, nTail, mCnt, nCnt, newTailMain, ci);
        if (curPerf < perfRes) {
            perfRes = curPerf;
            tailMain = newTailMain;
            baseTailSplitCnt = mergeLen + 1UL;
        }
    }
    return true;
}

bool OptimizeEdgeBasicBlock(AdaptiveSlidingWindow& asw, uint64_t mSize, uint64_t kSize, uint64_t nSize,
                             bool transA, bool transB, const CompileInfo& ci)
{
    uint64_t mCore = CeilDiv(mSize, asw.baseM);
    uint64_t nCore = CeilDiv(nSize, asw.baseN);
    if (mCore == 1UL || nCore == 1UL) {
        return true;
    }

    uint64_t mBaseTail = mSize % asw.baseM;
    uint64_t nBaseTail = nSize % asw.baseN;
    // For MxFP4: isMxfp4 is always true
    bool isMxfp4 = true;
    bool balanceAfterFixp = kSize < static_cast<uint64_t>(BASIC_BLOCK_SIZE_1024);
    bool isInnerAxisAlign = GetSizeWithDataType(kSize) % MTE2_CACHELINE_SIZE == 0UL;
    if (mBaseTail > 0UL && !transA &&
        (isInnerAxisAlign || (mSize >= LOAD_BALANCE_THRESHOLD && !isMxfp4))) {
        if (!GetOuterMAxisTailCnt(asw, mSize, asw.mBaseTailSplitCnt, asw.mTailMain)) {
            return false;
        }
    }
    if (nBaseTail > 0UL && transB && !balanceAfterFixp &&
        (isInnerAxisAlign || (nSize >= LOAD_BALANCE_THRESHOLD))) {
        if (!GetOuterNAxisTailCnt(asw, mSize, nSize, asw.nBaseTailSplitCnt, asw.nTailMain, ci)) {
            return false;
        }
    }
    return true;
}

} // anonymous namespace

// ============================================================================
// Public API
// ============================================================================
DualLevelQuantBatchMatmulBasicTilingData ComputeDualLevelQuantBatchMatmulTiling(
    uint64_t mSize, uint64_t kSize, uint64_t nSize,
    bool transA, bool transB, bool hasBias,
    uint64_t level0GroupSize,
    uint64_t& blockDim)
{
    CompileInfo ci = GetCompileInfo();
    if (ci.aicNum == 0 || ci.aivNum == 0) {
        throw std::runtime_error("Platform info: aicNum/aivNum is 0");
    }
    if (ci.aivNum != 2 * ci.aicNum) {
        printf("WARNING: aicNum:aivNum should be 1:2, actual aicNum=%u, aivNum=%u\n", ci.aicNum, ci.aivNum);
    }

    printf("Platform: aicNum=%u, aivNum=%u, ubSize=%lu, l1Size=%lu, l0cSize=%lu, l0aSize=%lu, l0bSize=%lu\n",
           ci.aicNum, ci.aivNum, ci.ubSize, ci.l1Size, ci.l0cSize, ci.l0aSize, ci.l0bSize);

    AdaptiveSlidingWindow asw;

    // 1. Calculate basic block
    CalcBasicBlock(asw, mSize, nSize, kSize, transA, transB, ci);

    // 2. Calculate sliding window info
    asw.mBlockCnt = CeilDiv(mSize, asw.baseM);
    asw.nBlockCnt = CeilDiv(nSize, asw.baseN);
    asw.totalBlockCnt = asw.mBlockCnt * asw.nBlockCnt;
    asw.mTail = mSize - (asw.mBlockCnt - 1) * asw.baseM;
    asw.nTail = nSize - (asw.nBlockCnt - 1) * asw.baseN;
    asw.totalWinCnt = CeilDiv(asw.totalBlockCnt, static_cast<uint64_t>(ci.aicNum));
    asw.tailWinBlockCnt = (asw.totalBlockCnt) % ci.aicNum;

    if (asw.useTailWinLogic) {
        CalcTailBasicBlock(asw, nSize, transB, ci);
    }

    // 3. Load balance reset
    asw.mBaseTailSplitCnt = 1UL;
    asw.nBaseTailSplitCnt = 1UL;
    asw.mTailMain = 0UL;
    asw.nTailMain = 0UL;

    // 4. Optimize edge basic block
    if (!OptimizeEdgeBasicBlock(asw, mSize, kSize, nSize, transA, transB, ci)) {
        throw std::runtime_error("OptimizeEdgeBasicBlock failed");
    }

    // 5. Set tiling data
    uint32_t usedCoreNum = CalBlockDim(asw, ci);
    blockDim = usedCoreNum;

    DualLevelQuantBatchMatmulBasicTilingData tilingData{};
    tilingData.l1BufferNum = DB_SIZE;
    tilingData.hasBias = hasBias;
    tilingData.l2CacheDisable = L2CacheMode::L2_CACHE_DEFAULT;
    tilingData.usedCoreNum = usedCoreNum;
    tilingData.mSize = static_cast<uint32_t>(mSize);
    tilingData.nSize = static_cast<uint32_t>(nSize);
    tilingData.kSize = static_cast<uint32_t>(kSize);
    tilingData.mL1Size = static_cast<uint32_t>(asw.baseM);
    tilingData.nL1Size = static_cast<uint32_t>(asw.baseN);
    tilingData.kL1Size = static_cast<uint32_t>(asw.baseK);
    tilingData.level0GroupSize = static_cast<uint32_t>(level0GroupSize);

    tilingData.mTailTile = static_cast<uint32_t>(asw.mTailTile);
    tilingData.nTailTile = static_cast<uint32_t>(asw.nTailTile);
    tilingData.mBaseTailSplitCnt = static_cast<uint32_t>(asw.mBaseTailSplitCnt);
    tilingData.nBaseTailSplitCnt = static_cast<uint32_t>(asw.nBaseTailSplitCnt);
    tilingData.mTailMain = static_cast<uint32_t>(asw.mTailMain);
    tilingData.nTailMain = static_cast<uint32_t>(asw.nTailMain);

    printf("Tiling: coreNum=%u, baseM=%lu, baseN=%lu, baseK=%lu, "
           "mTailTile=%lu, nTailTile=%lu, mBaseTailSplitCnt=%lu, nBaseTailSplitCnt=%lu\n",
           usedCoreNum, asw.baseM, asw.baseN, asw.baseK,
           asw.mTailTile, asw.nTailTile, asw.mBaseTailSplitCnt, asw.nBaseTailSplitCnt);

    return tilingData;
}
