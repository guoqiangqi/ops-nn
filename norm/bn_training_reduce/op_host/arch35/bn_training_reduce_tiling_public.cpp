#include "bn_training_reduce_tiling_public.h"

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

namespace optiling {
namespace {

constexpr int64_t kCacheBytes = 16 * 1024;
constexpr int64_t kFp32Bytes = 4;

int64_t CeilDiv(int64_t value, int64_t divisor)
{
    return value / divisor + (value % divisor != 0 ? 1 : 0);
}

bool TryAddNonNegative(int64_t lhs, int64_t rhs, int64_t& result)
{
    if (lhs < 0 || rhs < 0 ||
        lhs > std::numeric_limits<int64_t>::max() - rhs) {
        return false;
    }
    result = lhs + rhs;
    return true;
}

bool TryMulNonNegative(int64_t lhs, int64_t rhs, int64_t& result)
{
    if (lhs < 0 || rhs < 0 ||
        (lhs != 0 &&
         rhs > std::numeric_limits<int64_t>::max() / lhs)) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

bool TryCeilAlignNonNegative(int64_t value, int64_t alignment,
                             int64_t& result)
{
    if (value < 0 || alignment <= 0) {
        return false;
    }
    return TryMulNonNegative(CeilDiv(value, alignment), alignment,
                             result);
}

int64_t FloorAlign(int64_t value, int64_t alignment)
{
    return value - value % alignment;
}

int64_t DTypeSize(BNTrainingReducePublicDType dtype)
{
    switch (dtype) {
        case BNTrainingReducePublicDType::FLOAT16:
        case BNTrainingReducePublicDType::BFLOAT16:
            return 2;
        case BNTrainingReducePublicDType::FLOAT32:
            return 4;
        default:
            return 0;
    }
}

bool TryComputeGroupWorkspaceSize(int64_t rGroupCnt, int64_t channels,
                                  size_t systemWorkspaceSize,
                                  size_t& workspaceSize)
{
    if (rGroupCnt <= 0 || channels <= 0) {
        return false;
    }
    constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();
    const size_t groups = static_cast<size_t>(rGroupCnt);
    const size_t channelCount = static_cast<size_t>(channels);
    if (groups > kMaxSize / channelCount) {
        return false;
    }
    const size_t elements = groups * channelCount;
    if (elements > kMaxSize / static_cast<size_t>(kFp32Bytes)) {
        return false;
    }
    const size_t userBytes =
        elements * static_cast<size_t>(kFp32Bytes);
    if (systemWorkspaceSize > kMaxSize - userBytes) {
        return false;
    }
    workspaceSize = systemWorkspaceSize + userBytes;
    return true;
}

struct TilingContext {
    std::vector<int64_t> axisShape;
    std::vector<bool> isReduce;
    std::array<int64_t, MAX_PATTERN_RANK> axisStride = {};
    int32_t axisNum = 0;
    bool isTailR = false;
    bool isGroup = false;
    int64_t coreNum = 0;
    int64_t ubSize = 0;
    int64_t blockSize = 0;
    int64_t cacheLineSize = 0;
    int64_t dtypeSize = 0;
    int32_t aSplitAxisIdx = 0;
    int32_t rSplitAxisIdx = 0;
    int64_t aUbFactor = 0;
    int64_t aUbFactorAlign = 0;
    int64_t rUbFactor = 0;
    int64_t rUbFactorAlign = 0;
    int64_t innerAProd = 0;
    int64_t innerAProdAlign = 0;
    int64_t innerRProd = 0;
    int64_t innerRProdAlign = 0;
    int64_t aSplitChunkCnt = 0;
    int64_t aLoopCntTotal = 0;
    int64_t rLoopCntTotal = 0;
    int64_t aSmallCoreLoopCnt = 0;
    int64_t aBigCoreLoopCnt = 0;
    int32_t aBigCoreCnt = 0;
    int32_t usedCoreNum = 0;
    int64_t rGroupCnt = 0;
    int64_t preReduceUbSize = 0;
    int64_t postReduceUbSize = 0;
    int64_t tmpBufUbSize = 0;
    bool ubGatePassed = false;
    bool cacheGatePassed = false;
    bool arithmeticOverflow = false;
};

BNTrainingReducePublicStatus ValidateInputs(
    const BNTrainingReducePublicInputs& inputs)
{
    if (!inputs.inputPresent) {
        return BNTrainingReducePublicStatus::NULL_INPUT;
    }
    if (inputs.rank != 4 ||
        inputs.format != BNTrainingReducePublicFormat::NCHW) {
        return BNTrainingReducePublicStatus::SHAPE_MISMATCH;
    }
    if (std::any_of(inputs.shape.begin(), inputs.shape.end(),
                    [](int64_t dim) { return dim < 0; })) {
        return BNTrainingReducePublicStatus::SHAPE_MISMATCH;
    }
    if (DTypeSize(inputs.inputDtype) == 0) {
        return BNTrainingReducePublicStatus::DTYPE_NOT_SUPPORTED;
    }
    const int64_t channels = inputs.shape[1];
    if (inputs.sumRank != 1 || inputs.sumDim0 != channels ||
        inputs.squareSumRank != 1 ||
        inputs.squareSumDim0 != channels) {
        return BNTrainingReducePublicStatus::SHAPE_MISMATCH;
    }
    if (inputs.sumDtype != BNTrainingReducePublicDType::FLOAT32 ||
        inputs.squareSumDtype != BNTrainingReducePublicDType::FLOAT32) {
        return BNTrainingReducePublicStatus::DTYPE_NOT_SUPPORTED;
    }
    if (inputs.coreNum <= 0 ||
        inputs.coreNum > std::numeric_limits<int32_t>::max() ||
        inputs.ubSize <= 0 ||
        inputs.blockSize <= 0 || inputs.cacheLineSize <= 0 ||
        inputs.vectorSize <= 0 ||
        inputs.blockSize < DTypeSize(inputs.inputDtype)) {
        return BNTrainingReducePublicStatus::TILING_FAILED;
    }
    return BNTrainingReducePublicStatus::SUCCESS;
}

BNTrainingReduceEmptyKind ClassifyEmpty(
    const BNTrainingReducePublicInputs& inputs)
{
    if (inputs.shape[1] == 0) {
        return BNTrainingReduceEmptyKind::EMPTY_A;
    }
    if (inputs.shape[0] == 0 || inputs.shape[2] == 0 ||
        inputs.shape[3] == 0) {
        return BNTrainingReduceEmptyKind::EMPTY_R;
    }
    return BNTrainingReduceEmptyKind::NORMAL;
}

bool NormalizePattern(const BNTrainingReducePublicInputs& inputs,
                      TilingContext& ctx)
{
    ctx.coreNum = inputs.coreNum;
    ctx.ubSize = inputs.ubSize;
    ctx.blockSize = inputs.blockSize;
    ctx.cacheLineSize = inputs.cacheLineSize;
    ctx.dtypeSize = DTypeSize(inputs.inputDtype);

    constexpr std::array<bool, 4> kInitialTypes = {
        true, false, true, true};
    for (size_t i = 0; i < inputs.shape.size(); ++i) {
        if (inputs.shape[i] != 1) {
            ctx.axisShape.push_back(inputs.shape[i]);
            ctx.isReduce.push_back(kInitialTypes[i]);
        }
    }
    if (ctx.axisShape.empty()) {
        ctx.axisShape.push_back(1);
        ctx.isReduce.push_back(false);
    }

    std::vector<int64_t> fusedShape;
    std::vector<bool> fusedTypes;
    for (size_t i = 0; i < ctx.axisShape.size(); ++i) {
        if (!fusedTypes.empty() && fusedTypes.back() == ctx.isReduce[i]) {
            int64_t fusedSize = 0;
            if (!TryMulNonNegative(fusedShape.back(), ctx.axisShape[i],
                                   fusedSize)) {
                ctx.arithmeticOverflow = true;
                return false;
            }
            fusedShape.back() = fusedSize;
        } else {
            fusedShape.push_back(ctx.axisShape[i]);
            fusedTypes.push_back(ctx.isReduce[i]);
        }
    }
    ctx.axisShape = std::move(fusedShape);
    ctx.isReduce = std::move(fusedTypes);

    if (ctx.isReduce.front()) {
        ctx.axisShape.insert(ctx.axisShape.begin(), 1);
        ctx.isReduce.insert(ctx.isReduce.begin(), false);
    }
    const bool hasReduce = std::any_of(
        ctx.isReduce.begin(), ctx.isReduce.end(), [](bool value) {
            return value;
        });
    if (!hasReduce) {
        if (ctx.axisShape.size() == 1 && ctx.axisShape[0] == 1) {
            ctx.axisShape.push_back(1);
            ctx.isReduce.push_back(true);
        } else {
            ctx.axisShape.insert(ctx.axisShape.begin(), {1, 1});
            ctx.isReduce.insert(ctx.isReduce.begin(), {false, true});
        }
    }

    ctx.axisNum = static_cast<int32_t>(ctx.axisShape.size());
    int64_t stride = 1;
    for (int32_t i = ctx.axisNum - 1; i >= 0; --i) {
        ctx.axisStride[static_cast<size_t>(i)] = stride;
        int64_t nextStride = 0;
        if (!TryMulNonNegative(
                stride, ctx.axisShape[static_cast<size_t>(i)],
                nextStride)) {
            ctx.arithmeticOverflow = true;
            return false;
        }
        stride = nextStride;
    }
    int64_t tensorBytes = 0;
    if (!TryMulNonNegative(stride, ctx.dtypeSize, tensorBytes)) {
        ctx.arithmeticOverflow = true;
        return false;
    }
    ctx.isTailR = (ctx.axisNum % 2 == 0);
    return true;
}

int32_t LastAxis(const TilingContext& ctx, bool wantReduce)
{
    for (int32_t i = ctx.axisNum - 1; i >= 0; --i) {
        if (ctx.isReduce[static_cast<size_t>(i)] == wantReduce) {
            return i;
        }
    }
    return -1;
}

int32_t PrevAxis(const TilingContext& ctx, int32_t from, bool wantReduce)
{
    for (int32_t i = from - 1; i >= 0; --i) {
        if (ctx.isReduce[static_cast<size_t>(i)] == wantReduce) {
            return i;
        }
    }
    return -1;
}

bool ComputeAUbFactor(TilingContext& ctx, int64_t maxInnerAElems)
{
    const int32_t lastA = LastAxis(ctx, false);
    const int64_t blockElems = ctx.blockSize / ctx.dtypeSize;
    int64_t target = maxInnerAElems;
    if (ctx.isTailR) {
        int64_t totalA = 1;
        for (int32_t i = 0; i < ctx.axisNum; i += 2) {
            if (!TryMulNonNegative(
                    totalA, ctx.axisShape[static_cast<size_t>(i)],
                    totalA)) {
                ctx.arithmeticOverflow = true;
                return false;
            }
        }
        target = std::min(target, CeilDiv(totalA, ctx.coreNum));
    }
    target = std::max<int64_t>(target, 1);

    ctx.innerAProd = 1;
    ctx.innerAProdAlign = 1;
    ctx.aSplitAxisIdx = lastA;
    while (true) {
        int64_t currentSpan = 0;
        if (!TryMulNonNegative(
                ctx.axisShape[static_cast<size_t>(ctx.aSplitAxisIdx)],
                ctx.innerAProdAlign, currentSpan)) {
            ctx.arithmeticOverflow = true;
            return false;
        }
        if (currentSpan >= target) {
            break;
        }
        const int32_t prev = PrevAxis(ctx, ctx.aSplitAxisIdx, false);
        if (prev < 0) {
            break;
        }
        const int64_t size =
            ctx.axisShape[static_cast<size_t>(ctx.aSplitAxisIdx)];
        int64_t alignedSize = size;
        if (ctx.aSplitAxisIdx == lastA && !ctx.isTailR &&
            !TryCeilAlignNonNegative(size, blockElems, alignedSize)) {
            ctx.arithmeticOverflow = true;
            return false;
        }
        if (!TryMulNonNegative(ctx.innerAProd, size,
                               ctx.innerAProd) ||
            !TryMulNonNegative(ctx.innerAProdAlign, alignedSize,
                               ctx.innerAProdAlign)) {
            ctx.arithmeticOverflow = true;
            return false;
        }
        ctx.aSplitAxisIdx = prev;
    }
    const int64_t splitSize =
        ctx.axisShape[static_cast<size_t>(ctx.aSplitAxisIdx)];
    ctx.aUbFactor = std::min(
        CeilDiv(target, ctx.innerAProdAlign), splitSize);
    ctx.aUbFactor = std::max<int64_t>(ctx.aUbFactor, 1);
    ctx.aUbFactorAlign = ctx.aUbFactor;
    if (ctx.aSplitAxisIdx == lastA && !ctx.isTailR &&
        !TryCeilAlignNonNegative(ctx.aUbFactor, blockElems,
                                 ctx.aUbFactorAlign)) {
        ctx.arithmeticOverflow = true;
        return false;
    }
    return true;
}

bool ComputeRiMax(TilingContext& ctx, int64_t& rMax)
{
    rMax = 0;
    if (ctx.ubSize <= kCacheBytes) {
        return true;
    }
    const int64_t ubAvailable = ctx.ubSize - kCacheBytes;
    int64_t aUnit = 0;
    if (!TryMulNonNegative(ctx.aUbFactorAlign, ctx.innerAProdAlign,
                           aUnit)) {
        ctx.arithmeticOverflow = true;
        return false;
    }
    const int64_t bytesPerRElem =
        2 * ctx.dtypeSize + 2 * kFp32Bytes;
    int64_t outputBytes = 0;
    int64_t denominator = 0;
    if (!TryMulNonNegative(aUnit, kFp32Bytes, outputBytes) ||
        !TryMulNonNegative(aUnit, bytesPerRElem, denominator)) {
        ctx.arithmeticOverflow = true;
        return false;
    }
    if (aUnit <= 0 || outputBytes >= ubAvailable) {
        return true;
    }
    const int64_t numerator = ubAvailable - outputBytes;
    rMax = numerator / denominator;
    return true;
}

bool ComputeRUbFactor(TilingContext& ctx)
{
    int64_t rMax = 0;
    if (!ComputeRiMax(ctx, rMax)) {
        return false;
    }
    if (rMax < 1) {
        return false;
    }
    const int32_t lastR = LastAxis(ctx, true);
    const int64_t blockElems = ctx.blockSize / ctx.dtypeSize;
    ctx.innerRProd = 1;
    ctx.innerRProdAlign = 1;
    ctx.rSplitAxisIdx = lastR;
    while (true) {
        int64_t currentSpan = 0;
        if (!TryMulNonNegative(
                ctx.axisShape[static_cast<size_t>(ctx.rSplitAxisIdx)],
                ctx.innerRProdAlign, currentSpan)) {
            ctx.arithmeticOverflow = true;
            return false;
        }
        if (currentSpan > rMax) {
            break;
        }
        const int32_t prev = PrevAxis(ctx, ctx.rSplitAxisIdx, true);
        if (prev < 0) {
            break;
        }
        const int64_t size =
            ctx.axisShape[static_cast<size_t>(ctx.rSplitAxisIdx)];
        int64_t alignedSize = size;
        if (ctx.rSplitAxisIdx == lastR && ctx.isTailR &&
            !TryCeilAlignNonNegative(size, blockElems, alignedSize)) {
            ctx.arithmeticOverflow = true;
            return false;
        }
        if (!TryMulNonNegative(ctx.innerRProd, size,
                               ctx.innerRProd) ||
            !TryMulNonNegative(ctx.innerRProdAlign, alignedSize,
                               ctx.innerRProdAlign)) {
            ctx.arithmeticOverflow = true;
            return false;
        }
        ctx.rSplitAxisIdx = prev;
    }
    const int64_t splitSize =
        ctx.axisShape[static_cast<size_t>(ctx.rSplitAxisIdx)];
    ctx.rUbFactor = std::min(rMax / ctx.innerRProdAlign, splitSize);
    if (ctx.rUbFactor < 1) {
        return false;
    }
    if (ctx.isTailR && ctx.rSplitAxisIdx == lastR &&
        ctx.rUbFactor < splitSize) {
        ctx.rUbFactor = FloorAlign(ctx.rUbFactor, blockElems);
        if (ctx.rUbFactor == 0) {
            return false;
        }
    }
    ctx.rUbFactorAlign = ctx.rUbFactor;
    if (ctx.isTailR && ctx.rSplitAxisIdx == lastR &&
        !TryCeilAlignNonNegative(ctx.rUbFactor, blockElems,
                                 ctx.rUbFactorAlign)) {
        ctx.arithmeticOverflow = true;
        return false;
    }
    return true;
}

bool RIsFullyLoaded(const TilingContext& ctx)
{
    return ctx.rUbFactor ==
               ctx.axisShape[static_cast<size_t>(ctx.rSplitAxisIdx)] &&
           PrevAxis(ctx, ctx.rSplitAxisIdx, true) < 0;
}

bool ExpandAIfRFullyLoaded(TilingContext& ctx)
{
    if (!RIsFullyLoaded(ctx)) {
        return true;
    }
    int64_t rPadded = 0;
    if (!TryMulNonNegative(ctx.rUbFactorAlign, ctx.innerRProdAlign,
                           rPadded)) {
        ctx.arithmeticOverflow = true;
        return false;
    }
    const int64_t bytesPerRElem =
        2 * ctx.dtypeSize + 2 * kFp32Bytes;
    int64_t inputAndTmpBytes = 0;
    int64_t bytesPerA = 0;
    if (!TryMulNonNegative(rPadded, bytesPerRElem,
                           inputAndTmpBytes) ||
        !TryAddNonNegative(inputAndTmpBytes, kFp32Bytes,
                           bytesPerA)) {
        ctx.arithmeticOverflow = true;
        return false;
    }
    if (ctx.ubSize <= kCacheBytes || bytesPerA <= 0) {
        return false;
    }
    const int64_t solvedA =
        (ctx.ubSize - kCacheBytes) / bytesPerA;
    int64_t totalA = 1;
    for (int32_t i = 0; i < ctx.axisNum; i += 2) {
        if (!TryMulNonNegative(
                totalA, ctx.axisShape[static_cast<size_t>(i)],
                totalA)) {
            ctx.arithmeticOverflow = true;
            return false;
        }
    }
    int64_t target = std::min(solvedA, totalA);
    target = std::min(target, kCacheBytes / kFp32Bytes);
    int64_t currentAUnit = 0;
    if (!TryMulNonNegative(ctx.aUbFactorAlign,
                           ctx.innerAProdAlign, currentAUnit)) {
        ctx.arithmeticOverflow = true;
        return false;
    }
    if (target <= currentAUnit) {
        return true;
    }

    const int32_t lastA = LastAxis(ctx, false);
    const int64_t blockElems = ctx.blockSize / ctx.dtypeSize;
    ctx.innerAProd = 1;
    ctx.innerAProdAlign = 1;
    ctx.aSplitAxisIdx = lastA;
    while (true) {
        int64_t currentSpan = 0;
        if (!TryMulNonNegative(
                ctx.axisShape[static_cast<size_t>(ctx.aSplitAxisIdx)],
                ctx.innerAProdAlign, currentSpan)) {
            ctx.arithmeticOverflow = true;
            return false;
        }
        if (currentSpan >= target) {
            break;
        }
        const int32_t prev = PrevAxis(ctx, ctx.aSplitAxisIdx, false);
        if (prev < 0) {
            break;
        }
        const int64_t size =
            ctx.axisShape[static_cast<size_t>(ctx.aSplitAxisIdx)];
        int64_t alignedSize = size;
        if (ctx.aSplitAxisIdx == lastA && !ctx.isTailR &&
            !TryCeilAlignNonNegative(size, blockElems, alignedSize)) {
            ctx.arithmeticOverflow = true;
            return false;
        }
        if (!TryMulNonNegative(ctx.innerAProd, size,
                               ctx.innerAProd) ||
            !TryMulNonNegative(ctx.innerAProdAlign, alignedSize,
                               ctx.innerAProdAlign)) {
            ctx.arithmeticOverflow = true;
            return false;
        }
        ctx.aSplitAxisIdx = prev;
    }
    const int64_t splitSize =
        ctx.axisShape[static_cast<size_t>(ctx.aSplitAxisIdx)];
    const int64_t aTotalUb =
        std::min(target / ctx.innerAProdAlign, splitSize);
    if (!ctx.isTailR && ctx.aSplitAxisIdx == lastA) {
        const int64_t aligned = FloorAlign(aTotalUb, blockElems);
        if (aligned == 0) {
            return false;
        }
        ctx.aUbFactor = aligned;
        if (!TryCeilAlignNonNegative(aligned, blockElems,
                                     ctx.aUbFactorAlign)) {
            ctx.arithmeticOverflow = true;
            return false;
        }
    } else {
        ctx.aUbFactor = aTotalUb;
        ctx.aUbFactorAlign = aTotalUb;
    }
    return true;
}

bool ComputeRLoopCnt(TilingContext& ctx)
{
    int64_t outerRProd = 1;
    for (int32_t i = 1; i < ctx.rSplitAxisIdx; i += 2) {
        if (!TryMulNonNegative(
                outerRProd, ctx.axisShape[static_cast<size_t>(i)],
                outerRProd)) {
            ctx.arithmeticOverflow = true;
            return false;
        }
    }
    const int64_t splitSize =
        ctx.axisShape[static_cast<size_t>(ctx.rSplitAxisIdx)];
    if (!TryMulNonNegative(
            outerRProd, CeilDiv(splitSize, ctx.rUbFactor),
            ctx.rLoopCntTotal)) {
        ctx.arithmeticOverflow = true;
        return false;
    }
    return true;
}

int64_t ComputeCacheCount(int64_t rLoopCntTotal)
{
    int64_t cacheCount = 0;
    for (int64_t loops = rLoopCntTotal; loops > 0; loops >>= 1) {
        ++cacheCount;
    }
    return cacheCount;
}

bool FitsCache(TilingContext& ctx)
{
    const int64_t cacheCount = ComputeCacheCount(ctx.rLoopCntTotal);
    int64_t aUnit = 0;
    int64_t cachedElements = 0;
    int64_t cacheBytes = 0;
    if (!TryMulNonNegative(ctx.aUbFactorAlign, ctx.innerAProdAlign,
                           aUnit) ||
        !TryMulNonNegative(cacheCount, aUnit, cachedElements) ||
        !TryMulNonNegative(cachedElements, kFp32Bytes, cacheBytes)) {
        ctx.arithmeticOverflow = true;
        return false;
    }
    return cacheCount > 0 && cacheBytes <= kCacheBytes;
}

bool FitsUb(TilingContext& ctx)
{
    int64_t aUnit = 0;
    int64_t rUnit = 0;
    int64_t unit = 0;
    int64_t rawPreBytes = 0;
    int64_t rawTmpBytes = 0;
    int64_t rawOutBytes = 0;
    int64_t preBytes = 0;
    int64_t tmpBytes = 0;
    int64_t outBytes = 0;
    if (!TryMulNonNegative(ctx.aUbFactorAlign, ctx.innerAProdAlign,
                           aUnit) ||
        !TryMulNonNegative(ctx.rUbFactorAlign, ctx.innerRProdAlign,
                           rUnit) ||
        !TryMulNonNegative(aUnit, rUnit, unit) ||
        !TryMulNonNegative(unit, ctx.dtypeSize, rawPreBytes) ||
        !TryMulNonNegative(unit, kFp32Bytes, rawTmpBytes) ||
        !TryMulNonNegative(aUnit, kFp32Bytes, rawOutBytes) ||
        !TryCeilAlignNonNegative(rawPreBytes, ctx.blockSize,
                                 preBytes) ||
        !TryCeilAlignNonNegative(rawTmpBytes, ctx.blockSize,
                                 tmpBytes) ||
        !TryCeilAlignNonNegative(rawOutBytes, ctx.blockSize,
                                 outBytes)) {
        ctx.arithmeticOverflow = true;
        return false;
    }
    int64_t ubBytes = kCacheBytes;
    for (const int64_t bytes : {preBytes, preBytes, tmpBytes,
                                tmpBytes, outBytes}) {
        if (!TryAddNonNegative(ubBytes, bytes, ubBytes)) {
            ctx.arithmeticOverflow = true;
            return false;
        }
    }
    return ubBytes <= ctx.ubSize;
}

bool ComputeUbSplit(TilingContext& ctx)
{
    int64_t aTarget = ctx.cacheLineSize / ctx.dtypeSize;
    while (aTarget >= 1) {
        if (!ComputeAUbFactor(ctx, aTarget)) {
            return false;
        }
        const bool hasRFactor = ComputeRUbFactor(ctx);
        if (ctx.arithmeticOverflow) {
            return false;
        }
        const bool expandedA =
            hasRFactor && ExpandAIfRFullyLoaded(ctx);
        if (ctx.arithmeticOverflow) {
            return false;
        }
        if (hasRFactor && expandedA) {
            if (!ComputeRLoopCnt(ctx)) {
                return false;
            }
            ctx.ubGatePassed = FitsUb(ctx);
            if (ctx.arithmeticOverflow) {
                return false;
            }
            ctx.cacheGatePassed = FitsCache(ctx);
            if (ctx.arithmeticOverflow) {
                return false;
            }
            if (ctx.ubGatePassed && ctx.cacheGatePassed) {
                return true;
            }
        }
        if (aTarget == 1) {
            break;
        }
        aTarget = std::max<int64_t>(1, aTarget / 2);
    }
    return false;
}

bool ComputeFusedALoopSplit(TilingContext& ctx)
{
    int64_t outerAProd = 1;
    for (int32_t i = 0; i < ctx.aSplitAxisIdx; i += 2) {
        if (!TryMulNonNegative(
                outerAProd, ctx.axisShape[static_cast<size_t>(i)],
                outerAProd)) {
            ctx.arithmeticOverflow = true;
            return false;
        }
    }
    const int64_t splitSize =
        ctx.axisShape[static_cast<size_t>(ctx.aSplitAxisIdx)];
    ctx.aSplitChunkCnt = CeilDiv(splitSize, ctx.aUbFactor);
    if (!TryMulNonNegative(outerAProd, ctx.aSplitChunkCnt,
                           ctx.aLoopCntTotal)) {
        ctx.arithmeticOverflow = true;
        return false;
    }
    ctx.aSmallCoreLoopCnt = ctx.aLoopCntTotal / ctx.coreNum;
    ctx.aBigCoreCnt =
        static_cast<int32_t>(ctx.aLoopCntTotal % ctx.coreNum);
    ctx.aBigCoreLoopCnt = ctx.aSmallCoreLoopCnt +
                          (ctx.aBigCoreCnt > 0 ? 1 : 0);
    ctx.usedCoreNum = ctx.aSmallCoreLoopCnt > 0
        ? static_cast<int32_t>(ctx.coreNum)
        : ctx.aBigCoreCnt;
    return true;
}

bool ComputeGroupSplit(TilingContext& ctx)
{
    int64_t totalOuter = 0;
    if (!TryMulNonNegative(ctx.aLoopCntTotal, ctx.rLoopCntTotal,
                           totalOuter)) {
        ctx.arithmeticOverflow = true;
        return false;
    }
    const int64_t perCore = CeilDiv(totalOuter, ctx.coreNum);
    int64_t numBlocks = CeilDiv(totalOuter, perCore);
    int64_t ceilBlocks = 0;
    if (!TryCeilAlignNonNegative(numBlocks, ctx.aLoopCntTotal,
                                 ceilBlocks)) {
        ctx.arithmeticOverflow = true;
        return false;
    }
    numBlocks = ceilBlocks <= ctx.coreNum
        ? ceilBlocks
        : FloorAlign(numBlocks, ctx.aLoopCntTotal);
    ctx.usedCoreNum = static_cast<int32_t>(numBlocks);
    ctx.rGroupCnt = numBlocks / ctx.aLoopCntTotal;
    ctx.isGroup = true;
    return true;
}

bool ComputeUbSizes(TilingContext& ctx)
{
    int64_t aUnit = 0;
    int64_t rUnit = 0;
    int64_t unit = 0;
    int64_t rawPreBytes = 0;
    int64_t rawPostBytes = 0;
    int64_t rawTmpBytes = 0;
    if (!TryMulNonNegative(ctx.aUbFactorAlign, ctx.innerAProdAlign,
                           aUnit) ||
        !TryMulNonNegative(ctx.rUbFactorAlign, ctx.innerRProdAlign,
                           rUnit) ||
        !TryMulNonNegative(aUnit, rUnit, unit) ||
        !TryMulNonNegative(unit, ctx.dtypeSize, rawPreBytes) ||
        !TryMulNonNegative(aUnit, kFp32Bytes, rawPostBytes) ||
        !TryMulNonNegative(unit, kFp32Bytes, rawTmpBytes) ||
        !TryCeilAlignNonNegative(rawPreBytes, ctx.blockSize,
                                 ctx.preReduceUbSize) ||
        !TryCeilAlignNonNegative(rawPostBytes, ctx.blockSize,
                                 ctx.postReduceUbSize) ||
        !TryCeilAlignNonNegative(rawTmpBytes, ctx.blockSize,
                                 ctx.tmpBufUbSize)) {
        ctx.arithmeticOverflow = true;
        return false;
    }
    return true;
}

void FillTilingData(const TilingContext& ctx,
                    BNTrainingReduceTilingData& tilingData)
{
    tilingData.axisNum = ctx.axisNum;
    for (int32_t i = 0; i < MAX_PATTERN_RANK; ++i) {
        tilingData.axisShape[i] = i < ctx.axisNum
            ? ctx.axisShape[static_cast<size_t>(i)] : 1;
        tilingData.axisStride[i] = i < ctx.axisNum
            ? ctx.axisStride[static_cast<size_t>(i)] : 0;
    }
    tilingData.aLoopCntTotal = ctx.aLoopCntTotal;
    tilingData.aSplitChunkCnt = ctx.aSplitChunkCnt;
    tilingData.aBigCoreLoopCnt = ctx.aBigCoreLoopCnt;
    tilingData.aSmallCoreLoopCnt = ctx.aSmallCoreLoopCnt;
    tilingData.aBigCoreCnt = ctx.aBigCoreCnt;
    tilingData.usedCoreNum = ctx.usedCoreNum;
    tilingData.aSplitAxisIdx = ctx.aSplitAxisIdx;
    tilingData.rSplitAxisIdx = ctx.rSplitAxisIdx;
    tilingData.aUbFactor = ctx.aUbFactor;
    tilingData.aUbFactorAlign = ctx.aUbFactorAlign;
    tilingData.rUbFactor = ctx.rUbFactor;
    tilingData.rUbFactorAlign = ctx.rUbFactorAlign;
    tilingData.innerAProd = ctx.innerAProd;
    tilingData.innerAProdAlign = ctx.innerAProdAlign;
    tilingData.innerRProd = ctx.innerRProd;
    tilingData.innerRProdAlign = ctx.innerRProdAlign;
    tilingData.rLoopCntTotal = ctx.rLoopCntTotal;
    tilingData.preReduceUbSize = ctx.preReduceUbSize;
    tilingData.postReduceUbSize = ctx.postReduceUbSize;
    tilingData.tmpBufUbSize = ctx.tmpBufUbSize;
    tilingData.cacheBufUbSize = kCacheBytes;
    tilingData.rGroupCnt = ctx.rGroupCnt;
}

BNTrainingReducePublicResult ComputeEmptyTiling(
    const BNTrainingReducePublicInputs& inputs,
    BNTrainingReduceEmptyKind emptyKind)
{
    BNTrainingReducePublicResult result;
    result.status = BNTrainingReducePublicStatus::SUCCESS;
    result.emptyKind = emptyKind;
    result.tilingKey = 2;
    result.workspaceSize = inputs.systemWorkspaceSize;
    result.scheduleMode = 0;
    if (emptyKind == BNTrainingReduceEmptyKind::EMPTY_A) {
        result.blockDim = 1;
        return result;
    }

    constexpr int64_t kMaxSingleBufBytes = 64 * 1024;
    constexpr int64_t kMinBytesPerCore = 4 * 1024;
    const int64_t channels = inputs.shape[1];
    const int64_t maxFactor = std::min(
        inputs.ubSize / kFp32Bytes, kMaxSingleBufBytes / kFp32Bytes);
    if (maxFactor <= 0) {
        result.status = BNTrainingReducePublicStatus::TILING_FAILED;
        return result;
    }
    const int64_t minFactor = CeilDiv(kMinBytesPerCore, kFp32Bytes);
    const int64_t factor = std::min(
        std::min(std::max(minFactor, CeilDiv(channels, inputs.coreNum)),
                 maxFactor),
        channels);
    const int64_t loops = CeilDiv(channels, factor);
    const int64_t smallLoops = loops / inputs.coreNum;
    const int32_t bigCores =
        static_cast<int32_t>(loops % inputs.coreNum);
    const int32_t usedCores = smallLoops > 0
        ? static_cast<int32_t>(inputs.coreNum)
        : bigCores;
    auto& td = result.tilingData;
    td.axisShape[0] = channels;
    td.usedCoreNum = usedCores;
    td.aLoopCntTotal = loops;
    td.aSplitChunkCnt = loops;
    td.aBigCoreLoopCnt = smallLoops + (bigCores > 0 ? 1 : 0);
    td.aSmallCoreLoopCnt = smallLoops;
    td.aBigCoreCnt = bigCores;
    td.aUbFactor = factor;
    int64_t rawPostBytes = 0;
    if (!TryMulNonNegative(factor, kFp32Bytes, rawPostBytes) ||
        !TryCeilAlignNonNegative(rawPostBytes, inputs.blockSize,
                                 td.postReduceUbSize)) {
        result.status = BNTrainingReducePublicStatus::TILING_FAILED;
        return result;
    }
    result.blockDim = static_cast<uint32_t>(std::max(usedCores, 1));
    return result;
}

bool IsAllZeroTilingData(const BNTrainingReduceTilingData& tilingData)
{
    if (tilingData.axisNum != 0 || tilingData.aLoopCntTotal != 0 ||
        tilingData.aSplitChunkCnt != 0 ||
        tilingData.aBigCoreLoopCnt != 0 ||
        tilingData.aSmallCoreLoopCnt != 0 ||
        tilingData.aBigCoreCnt != 0 || tilingData.usedCoreNum != 0 ||
        tilingData.aSplitAxisIdx != 0 ||
        tilingData.rSplitAxisIdx != 0 || tilingData.aUbFactor != 0 ||
        tilingData.aUbFactorAlign != 0 || tilingData.rUbFactor != 0 ||
        tilingData.rUbFactorAlign != 0 || tilingData.innerAProd != 0 ||
        tilingData.innerAProdAlign != 0 || tilingData.innerRProd != 0 ||
        tilingData.innerRProdAlign != 0 ||
        tilingData.rLoopCntTotal != 0 ||
        tilingData.preReduceUbSize != 0 ||
        tilingData.postReduceUbSize != 0 ||
        tilingData.tmpBufUbSize != 0 || tilingData.cacheBufUbSize != 0 ||
        tilingData.rGroupCnt != 0) {
        return false;
    }
    for (int32_t i = 0; i < MAX_PATTERN_RANK; ++i) {
        if (tilingData.axisShape[i] != 0 ||
            tilingData.axisStride[i] != 0) {
            return false;
        }
    }
    return true;
}

bool HasValidEmptyRTilingData(
    const BNTrainingReducePublicInputs& inputs,
    const BNTrainingReduceTilingData& tilingData)
{
    constexpr int64_t kMaxSingleBufBytes = 64 * 1024;
    constexpr int64_t kMinBytesPerCore = 4 * 1024;
    const int64_t channels = inputs.shape[1];
    const int64_t maxFactor = std::min(
        inputs.ubSize / kFp32Bytes,
        kMaxSingleBufBytes / kFp32Bytes);
    if (channels <= 0 || maxFactor <= 0) {
        return false;
    }
    const int64_t minFactor = CeilDiv(kMinBytesPerCore, kFp32Bytes);
    const int64_t expectedFactor = std::min(
        std::min(std::max(minFactor, CeilDiv(channels, inputs.coreNum)),
                 maxFactor),
        channels);
    const int64_t expectedLoops = CeilDiv(channels, expectedFactor);
    const int64_t expectedSmallLoops = expectedLoops / inputs.coreNum;
    const int32_t expectedBigCores =
        static_cast<int32_t>(expectedLoops % inputs.coreNum);
    const int32_t expectedUsedCores = expectedSmallLoops > 0
        ? static_cast<int32_t>(inputs.coreNum)
        : expectedBigCores;
    int64_t rawExpectedPostBytes = 0;
    int64_t expectedPostBytes = 0;
    if (!TryMulNonNegative(expectedFactor, kFp32Bytes,
                           rawExpectedPostBytes) ||
        !TryCeilAlignNonNegative(rawExpectedPostBytes,
                                 inputs.blockSize,
                                 expectedPostBytes)) {
        return false;
    }

    if (tilingData.axisNum != 0 ||
        tilingData.axisShape[0] != channels ||
        tilingData.aLoopCntTotal != expectedLoops ||
        tilingData.aSplitChunkCnt != expectedLoops ||
        tilingData.aBigCoreLoopCnt !=
            expectedSmallLoops + (expectedBigCores > 0 ? 1 : 0) ||
        tilingData.aSmallCoreLoopCnt != expectedSmallLoops ||
        tilingData.aBigCoreCnt != expectedBigCores ||
        tilingData.usedCoreNum != expectedUsedCores ||
        tilingData.aUbFactor != expectedFactor ||
        tilingData.postReduceUbSize != expectedPostBytes ||
        expectedPostBytes > kMaxSingleBufBytes ||
        expectedPostBytes > inputs.ubSize) {
        return false;
    }
    for (int32_t i = 0; i < MAX_PATTERN_RANK; ++i) {
        if ((i > 0 && tilingData.axisShape[i] != 0) ||
            tilingData.axisStride[i] != 0) {
            return false;
        }
    }
    return tilingData.aSplitAxisIdx == 0 &&
           tilingData.rSplitAxisIdx == 0 &&
           tilingData.aUbFactorAlign == 0 &&
           tilingData.rUbFactor == 0 &&
           tilingData.rUbFactorAlign == 0 &&
           tilingData.innerAProd == 0 &&
           tilingData.innerAProdAlign == 0 &&
           tilingData.innerRProd == 0 &&
           tilingData.innerRProdAlign == 0 &&
           tilingData.rLoopCntTotal == 0 &&
           tilingData.preReduceUbSize == 0 &&
           tilingData.tmpBufUbSize == 0 &&
           tilingData.cacheBufUbSize == 0 &&
           tilingData.rGroupCnt == 0;
}

bool HasValidNormalTailRTilingData(
    const BNTrainingReducePublicInputs& inputs,
    const BNTrainingReduceTilingData& tilingData)
{
    const int64_t dtypeSize = DTypeSize(inputs.inputDtype);
    const int32_t axisNum = tilingData.axisNum;
    if ((axisNum != 2 && axisNum != 4) || dtypeSize <= 0 ||
        tilingData.aSplitAxisIdx < 0 ||
        tilingData.aSplitAxisIdx >= axisNum ||
        tilingData.aSplitAxisIdx % 2 != 0 ||
        tilingData.rSplitAxisIdx < 0 ||
        tilingData.rSplitAxisIdx >= axisNum ||
        tilingData.rSplitAxisIdx % 2 != 1 ||
        tilingData.aUbFactor <= 0 || tilingData.rUbFactor <= 0 ||
        tilingData.aUbFactorAlign != tilingData.aUbFactor ||
        tilingData.cacheBufUbSize != kCacheBytes ||
        tilingData.rGroupCnt != 0) {
        return false;
    }

    int64_t expectedStride = 1;
    for (int32_t i = axisNum - 1; i >= 0; --i) {
        if (tilingData.axisShape[i] <= 0 ||
            tilingData.axisStride[i] != expectedStride) {
            return false;
        }
        if (!TryMulNonNegative(expectedStride,
                               tilingData.axisShape[i],
                               expectedStride)) {
            return false;
        }
    }
    for (int32_t i = axisNum; i < MAX_PATTERN_RANK; ++i) {
        if (tilingData.axisShape[i] != 1 ||
            tilingData.axisStride[i] != 0) {
            return false;
        }
    }

    int64_t expectedInnerA = 1;
    for (int32_t i = tilingData.aSplitAxisIdx + 2;
         i < axisNum; i += 2) {
        if (!TryMulNonNegative(expectedInnerA,
                               tilingData.axisShape[i],
                               expectedInnerA)) {
            return false;
        }
    }
    int64_t expectedInnerR = 1;
    int64_t expectedInnerRAlign = 1;
    const int32_t lastR = axisNum - 1;
    const int64_t blockElems = inputs.blockSize / dtypeSize;
    for (int32_t i = tilingData.rSplitAxisIdx + 2;
         i < axisNum; i += 2) {
        int64_t alignedSize = tilingData.axisShape[i];
        if (i == lastR &&
            !TryCeilAlignNonNegative(tilingData.axisShape[i],
                                     blockElems, alignedSize)) {
            return false;
        }
        if (!TryMulNonNegative(expectedInnerR,
                               tilingData.axisShape[i],
                               expectedInnerR) ||
            !TryMulNonNegative(expectedInnerRAlign, alignedSize,
                               expectedInnerRAlign)) {
            return false;
        }
    }
    if (tilingData.innerAProd != expectedInnerA ||
        tilingData.innerAProdAlign != expectedInnerA ||
        tilingData.innerRProd != expectedInnerR ||
        tilingData.innerRProdAlign != expectedInnerRAlign) {
        return false;
    }

    const int64_t aSplitSize =
        tilingData.axisShape[tilingData.aSplitAxisIdx];
    const int64_t rSplitSize =
        tilingData.axisShape[tilingData.rSplitAxisIdx];
    if (tilingData.aUbFactor > aSplitSize ||
        tilingData.rUbFactor > rSplitSize) {
        return false;
    }
    int64_t aUnit = 0;
    int64_t outputBytes = 0;
    if (!TryMulNonNegative(tilingData.aUbFactorAlign,
                           tilingData.innerAProdAlign, aUnit) ||
        !TryMulNonNegative(aUnit, kFp32Bytes, outputBytes) ||
        inputs.ubSize <= kCacheBytes ||
        outputBytes >= inputs.ubSize - kCacheBytes) {
        return false;
    }
    const int64_t rMaxNumerator =
        inputs.ubSize - kCacheBytes - outputBytes;
    const int64_t bytesPerR = 2 * dtypeSize + 2 * kFp32Bytes;
    int64_t rDenominator = 0;
    if (aUnit <= 0 || rMaxNumerator <= 0 ||
        !TryMulNonNegative(aUnit, bytesPerR, rDenominator)) {
        return false;
    }
    const int64_t rMax = rMaxNumerator / rDenominator;
    int64_t expectedRFactor = std::min(
        rMax / tilingData.innerRProdAlign, rSplitSize);
    if (tilingData.rSplitAxisIdx == lastR &&
        expectedRFactor < rSplitSize) {
        expectedRFactor = FloorAlign(expectedRFactor, blockElems);
    }
    int64_t expectedRFactorAlign = expectedRFactor;
    if (tilingData.rSplitAxisIdx == lastR &&
        !TryCeilAlignNonNegative(expectedRFactor, blockElems,
                                 expectedRFactorAlign)) {
        return false;
    }
    if (expectedRFactor <= 0 ||
        tilingData.rUbFactor != expectedRFactor ||
        tilingData.rUbFactorAlign != expectedRFactorAlign) {
        return false;
    }

    int64_t outerAProd = 1;
    for (int32_t i = 0; i < tilingData.aSplitAxisIdx; i += 2) {
        if (!TryMulNonNegative(outerAProd,
                               tilingData.axisShape[i],
                               outerAProd)) {
            return false;
        }
    }
    const int64_t expectedAChunks =
        CeilDiv(aSplitSize, tilingData.aUbFactor);
    int64_t expectedALoops = 0;
    if (!TryMulNonNegative(outerAProd, expectedAChunks,
                           expectedALoops)) {
        return false;
    }
    const int64_t expectedSmallLoops = expectedALoops / inputs.coreNum;
    const int32_t expectedBigCores =
        static_cast<int32_t>(expectedALoops % inputs.coreNum);
    const int32_t expectedUsedCores = expectedSmallLoops > 0
        ? static_cast<int32_t>(inputs.coreNum)
        : expectedBigCores;

    int64_t outerRProd = 1;
    for (int32_t i = 1; i < tilingData.rSplitAxisIdx; i += 2) {
        if (!TryMulNonNegative(outerRProd,
                               tilingData.axisShape[i],
                               outerRProd)) {
            return false;
        }
    }
    int64_t expectedRLoops = 0;
    if (!TryMulNonNegative(
            outerRProd, CeilDiv(rSplitSize, tilingData.rUbFactor),
            expectedRLoops)) {
        return false;
    }
    if (tilingData.aSplitChunkCnt != expectedAChunks ||
        tilingData.aLoopCntTotal != expectedALoops ||
        tilingData.aSmallCoreLoopCnt != expectedSmallLoops ||
        tilingData.aBigCoreCnt != expectedBigCores ||
        tilingData.aBigCoreLoopCnt !=
            expectedSmallLoops + (expectedBigCores > 0 ? 1 : 0) ||
        tilingData.usedCoreNum != expectedUsedCores ||
        tilingData.rLoopCntTotal != expectedRLoops) {
        return false;
    }

    int64_t rUnit = 0;
    int64_t unit = 0;
    int64_t rawPreBytes = 0;
    int64_t rawPostBytes = 0;
    int64_t rawTmpBytes = 0;
    int64_t expectedPreBytes = 0;
    int64_t expectedPostBytes = 0;
    int64_t expectedTmpBytes = 0;
    if (!TryMulNonNegative(tilingData.rUbFactorAlign,
                           tilingData.innerRProdAlign, rUnit) ||
        !TryMulNonNegative(aUnit, rUnit, unit) ||
        !TryMulNonNegative(unit, dtypeSize, rawPreBytes) ||
        !TryMulNonNegative(aUnit, kFp32Bytes, rawPostBytes) ||
        !TryMulNonNegative(unit, kFp32Bytes, rawTmpBytes) ||
        !TryCeilAlignNonNegative(rawPreBytes, inputs.blockSize,
                                 expectedPreBytes) ||
        !TryCeilAlignNonNegative(rawPostBytes, inputs.blockSize,
                                 expectedPostBytes) ||
        !TryCeilAlignNonNegative(rawTmpBytes, inputs.blockSize,
                                 expectedTmpBytes)) {
        return false;
    }
    int64_t ubBytes = kCacheBytes;
    for (const int64_t bytes : {expectedPreBytes, expectedPreBytes,
                                expectedTmpBytes, expectedTmpBytes,
                                expectedPostBytes}) {
        if (!TryAddNonNegative(ubBytes, bytes, ubBytes)) {
            return false;
        }
    }
    int64_t cachedElements = 0;
    int64_t cacheBytes = 0;
    if (!TryMulNonNegative(ComputeCacheCount(expectedRLoops), aUnit,
                           cachedElements) ||
        !TryMulNonNegative(cachedElements, kFp32Bytes,
                           cacheBytes)) {
        return false;
    }
    return tilingData.preReduceUbSize == expectedPreBytes &&
           tilingData.postReduceUbSize == expectedPostBytes &&
           tilingData.tmpBufUbSize == expectedTmpBytes &&
           ubBytes <= inputs.ubSize && cacheBytes <= kCacheBytes;
}

bool HasValidGroupTailRTilingData(
    const BNTrainingReducePublicInputs& inputs,
    const BNTrainingReduceTilingData& tilingData)
{
    if ((tilingData.axisNum != 2 && tilingData.axisNum != 4) ||
        tilingData.aLoopCntTotal <= 0 ||
        tilingData.aLoopCntTotal > inputs.coreNum / 2 ||
        tilingData.rLoopCntTotal < 2 || tilingData.rGroupCnt <= 0) {
        return false;
    }

    // Tail-R UB/R factors are common to key 4 and key 5. Validate them
    // through the key-4 view, replacing only the two Group-owned fields.
    BNTrainingReduceTilingData normalView = tilingData;
    const int64_t normalSmallLoops =
        tilingData.aLoopCntTotal / inputs.coreNum;
    const int32_t normalBigCoreCnt = static_cast<int32_t>(
        tilingData.aLoopCntTotal % inputs.coreNum);
    normalView.usedCoreNum = normalSmallLoops > 0
        ? static_cast<int32_t>(inputs.coreNum)
        : normalBigCoreCnt;
    normalView.rGroupCnt = 0;
    if (!HasValidNormalTailRTilingData(inputs, normalView)) {
        return false;
    }

    int64_t totalOuter = 0;
    if (!TryMulNonNegative(tilingData.aLoopCntTotal,
                           tilingData.rLoopCntTotal,
                           totalOuter)) {
        return false;
    }
    const int64_t perCore = CeilDiv(totalOuter, inputs.coreNum);
    int64_t expectedBlocks = CeilDiv(totalOuter, perCore);
    int64_t ceilBlocks = 0;
    if (!TryCeilAlignNonNegative(expectedBlocks,
                                 tilingData.aLoopCntTotal,
                                 ceilBlocks)) {
        return false;
    }
    expectedBlocks = ceilBlocks <= inputs.coreNum
        ? ceilBlocks
        : FloorAlign(expectedBlocks, tilingData.aLoopCntTotal);
    if (expectedBlocks <= 0 || expectedBlocks > inputs.coreNum ||
        expectedBlocks > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    const int64_t expectedGroups =
        expectedBlocks / tilingData.aLoopCntTotal;
    int64_t gridBlocks = 0;
    if (!TryMulNonNegative(tilingData.aLoopCntTotal,
                           tilingData.rGroupCnt, gridBlocks)) {
        return false;
    }
    if (tilingData.usedCoreNum != expectedBlocks ||
        tilingData.rGroupCnt != expectedGroups ||
        tilingData.usedCoreNum != gridBlocks ||
        tilingData.rGroupCnt > tilingData.rLoopCntTotal) {
        return false;
    }

    const int64_t rPerGroup =
        CeilDiv(tilingData.rLoopCntTotal, tilingData.rGroupCnt);
    int64_t lastGroupStart = 0;
    if (!TryMulNonNegative(tilingData.rGroupCnt - 1, rPerGroup,
                           lastGroupStart)) {
        return false;
    }
    const int64_t lastGroupCount =
        tilingData.rLoopCntTotal - lastGroupStart;
    if (lastGroupCount <= 0 || lastGroupCount > rPerGroup ||
        tilingData.rGroupCnt >
            tilingData.preReduceUbSize / kFp32Bytes) {
        return false;
    }

    const int64_t preInElems =
        tilingData.preReduceUbSize / kFp32Bytes;
    int64_t aRaw = preInElems / tilingData.rGroupCnt;
    aRaw = aRaw >= 8 ? FloorAlign(aRaw, 8) : aRaw;
    const int64_t aUbFactorP2 = std::min(
        {aRaw, tilingData.postReduceUbSize / kFp32Bytes,
         tilingData.tmpBufUbSize / kFp32Bytes, inputs.shape[1]});
    return aUbFactorP2 > 0;
}

BNTrainingReducePublicResult ComputeAllRoutes(
    const BNTrainingReducePublicInputs& inputs)
{
    BNTrainingReducePublicResult result;
    result.status = ValidateInputs(inputs);
    if (result.status != BNTrainingReducePublicStatus::SUCCESS) {
        return result;
    }

    const BNTrainingReduceEmptyKind emptyKind = ClassifyEmpty(inputs);
    if (emptyKind != BNTrainingReduceEmptyKind::NORMAL) {
        return ComputeEmptyTiling(inputs, emptyKind);
    }

    TilingContext ctx;
    if (!NormalizePattern(inputs, ctx) ||
        ctx.axisNum < 2 || ctx.axisNum > MAX_PATTERN_RANK ||
        !ComputeUbSplit(ctx)) {
        result.status = BNTrainingReducePublicStatus::TILING_FAILED;
        result.ubGatePassed = ctx.ubGatePassed;
        result.cacheGatePassed = ctx.cacheGatePassed;
        return result;
    }
    if (!ComputeFusedALoopSplit(ctx)) {
        result.status = BNTrainingReducePublicStatus::TILING_FAILED;
        return result;
    }
    if (ctx.aLoopCntTotal <= ctx.coreNum / 2 &&
        ctx.rLoopCntTotal >= 2) {
        if (!ComputeGroupSplit(ctx)) {
            result.status = BNTrainingReducePublicStatus::TILING_FAILED;
            return result;
        }
    }
    if (!ComputeUbSizes(ctx)) {
        result.status = BNTrainingReducePublicStatus::TILING_FAILED;
        return result;
    }

    result.status = BNTrainingReducePublicStatus::SUCCESS;
    result.emptyKind = BNTrainingReduceEmptyKind::NORMAL;
    result.tilingKey = (ctx.isGroup ? 1 : 0) + (ctx.isTailR ? 4 : 0);
    result.blockDim = static_cast<uint32_t>(ctx.usedCoreNum);
    result.workspaceSize = inputs.systemWorkspaceSize;
    if (ctx.isGroup && !TryComputeGroupWorkspaceSize(
            ctx.rGroupCnt, inputs.shape[1], inputs.systemWorkspaceSize,
            result.workspaceSize)) {
        result.status = BNTrainingReducePublicStatus::TILING_FAILED;
        return result;
    }
    result.scheduleMode = ctx.isGroup ? 1 : 0;
    result.ubGatePassed = ctx.ubGatePassed;
    result.cacheGatePassed = ctx.cacheGatePassed;
    FillTilingData(ctx, result.tilingData);
    return result;
}

} // namespace

BNTrainingReducePublicResult ComputeBNTrainingReduceBranch0Tiling(
    const BNTrainingReducePublicInputs& inputs)
{
    BNTrainingReducePublicResult result = ComputeAllRoutes(inputs);
    if (result.status != BNTrainingReducePublicStatus::SUCCESS) {
        return result;
    }

    const auto& tilingData = result.tilingData;
    const bool isNormalTailA =
        result.tilingKey == 0 &&
        result.emptyKind == BNTrainingReduceEmptyKind::NORMAL &&
        tilingData.axisNum == 3 && tilingData.rGroupCnt == 0;
    const bool hasValidCommonMeta =
        result.scheduleMode == 0 && result.ubGatePassed &&
        result.cacheGatePassed &&
        result.blockDim == static_cast<uint32_t>(tilingData.usedCoreNum) &&
        result.workspaceSize == inputs.systemWorkspaceSize;
    const bool matchesNormalRoute =
        tilingData.aLoopCntTotal > inputs.coreNum / 2 ||
        tilingData.rLoopCntTotal < 2;
    if (!isNormalTailA || !hasValidCommonMeta || !matchesNormalRoute) {
        BNTrainingReducePublicResult rejected;
        rejected.status = BNTrainingReducePublicStatus::TILING_FAILED;
        return rejected;
    }
    return result;
}

BNTrainingReducePublicResult ComputeBNTrainingReduceBranch1Tiling(
    const BNTrainingReducePublicInputs& inputs)
{
    BNTrainingReducePublicResult result = ComputeAllRoutes(inputs);
    if (result.status != BNTrainingReducePublicStatus::SUCCESS) {
        return result;
    }

    const auto& tilingData = result.tilingData;
    size_t expectedWorkspaceSize = 0;
    const bool hasWorkspace = TryComputeGroupWorkspaceSize(
        tilingData.rGroupCnt, inputs.shape[1],
        inputs.systemWorkspaceSize, expectedWorkspaceSize);
    const bool isGroupTailA =
        result.tilingKey == 1 &&
        result.emptyKind == BNTrainingReduceEmptyKind::NORMAL &&
        tilingData.axisNum == 3 && tilingData.rGroupCnt >= 1;
    const bool matchesGroupRoute =
        tilingData.aLoopCntTotal > 0 &&
        tilingData.aLoopCntTotal <= inputs.coreNum / 2 &&
        tilingData.rLoopCntTotal >= 2;
    const bool hasValidGrid =
        tilingData.usedCoreNum > 0 &&
        tilingData.usedCoreNum % tilingData.aLoopCntTotal == 0 &&
        tilingData.rGroupCnt ==
            tilingData.usedCoreNum / tilingData.aLoopCntTotal;
    const bool hasValidCommonMeta =
        result.scheduleMode == 1 && result.ubGatePassed &&
        result.cacheGatePassed &&
        result.blockDim == static_cast<uint32_t>(tilingData.usedCoreNum) &&
        hasWorkspace && result.workspaceSize == expectedWorkspaceSize;

    const int64_t preInElems =
        tilingData.preReduceUbSize / kFp32Bytes;
    int64_t aRaw = tilingData.rGroupCnt > 0
        ? preInElems / tilingData.rGroupCnt
        : 0;
    aRaw = aRaw >= 8 ? FloorAlign(aRaw, 8) : aRaw;
    const int64_t aUbFactorP2 = std::min(
        {aRaw, tilingData.postReduceUbSize / kFp32Bytes,
         tilingData.tmpBufUbSize / kFp32Bytes, inputs.shape[1]});
    const bool hasValidPhase2Fields = aUbFactorP2 > 0;
    if (!isGroupTailA || !matchesGroupRoute || !hasValidGrid ||
        !hasValidCommonMeta || !hasValidPhase2Fields) {
        BNTrainingReducePublicResult rejected;
        rejected.status = BNTrainingReducePublicStatus::TILING_FAILED;
        return rejected;
    }
    return result;
}

BNTrainingReducePublicResult ComputeBNTrainingReduceBranch2Tiling(
    const BNTrainingReducePublicInputs& inputs)
{
    BNTrainingReducePublicResult result = ComputeAllRoutes(inputs);
    if (result.status != BNTrainingReducePublicStatus::SUCCESS) {
        return result;
    }

    const BNTrainingReduceEmptyKind expectedKind = ClassifyEmpty(inputs);
    const auto& tilingData = result.tilingData;
    const bool hasValidCommonMeta =
        result.tilingKey == 2 && result.emptyKind == expectedKind &&
        result.scheduleMode == 0 &&
        result.workspaceSize == inputs.systemWorkspaceSize &&
        !result.ubGatePassed && !result.cacheGatePassed;
    const bool isValidEmptyA =
        expectedKind == BNTrainingReduceEmptyKind::EMPTY_A &&
        result.blockDim == 1 && IsAllZeroTilingData(tilingData);
    const bool isValidEmptyR =
        expectedKind == BNTrainingReduceEmptyKind::EMPTY_R &&
        tilingData.usedCoreNum > 0 &&
        result.blockDim ==
            static_cast<uint32_t>(tilingData.usedCoreNum) &&
        HasValidEmptyRTilingData(inputs, tilingData);
    if (!hasValidCommonMeta || (!isValidEmptyA && !isValidEmptyR)) {
        BNTrainingReducePublicResult rejected;
        rejected.status = BNTrainingReducePublicStatus::TILING_FAILED;
        return rejected;
    }
    return result;
}

BNTrainingReducePublicResult ComputeBNTrainingReduceBranch4Tiling(
    const BNTrainingReducePublicInputs& inputs)
{
    BNTrainingReducePublicResult result = ComputeAllRoutes(inputs);
    if (result.status != BNTrainingReducePublicStatus::SUCCESS) {
        return result;
    }

    const auto& tilingData = result.tilingData;
    const bool isNormalTailR =
        result.tilingKey == 4 &&
        result.emptyKind == BNTrainingReduceEmptyKind::NORMAL &&
        tilingData.rGroupCnt == 0;
    const bool matchesNormalRoute =
        tilingData.aLoopCntTotal > inputs.coreNum / 2 ||
        tilingData.rLoopCntTotal < 2;
    const bool hasValidCommonMeta =
        result.scheduleMode == 0 && result.ubGatePassed &&
        result.cacheGatePassed &&
        result.blockDim ==
            static_cast<uint32_t>(tilingData.usedCoreNum) &&
        result.workspaceSize == inputs.systemWorkspaceSize;
    if (!isNormalTailR || !matchesNormalRoute ||
        !hasValidCommonMeta ||
        !HasValidNormalTailRTilingData(inputs, tilingData)) {
        BNTrainingReducePublicResult rejected;
        rejected.status = BNTrainingReducePublicStatus::TILING_FAILED;
        return rejected;
    }
    return result;
}

BNTrainingReducePublicResult ComputeBNTrainingReduceBranch5Tiling(
    const BNTrainingReducePublicInputs& inputs)
{
    BNTrainingReducePublicResult result = ComputeAllRoutes(inputs);
    if (result.status != BNTrainingReducePublicStatus::SUCCESS) {
        return result;
    }

    const auto& tilingData = result.tilingData;
    size_t expectedWorkspaceSize = 0;
    const bool hasWorkspace = TryComputeGroupWorkspaceSize(
        tilingData.rGroupCnt, inputs.shape[1],
        inputs.systemWorkspaceSize, expectedWorkspaceSize);
    const bool isGroupTailR =
        result.tilingKey == 5 &&
        result.emptyKind == BNTrainingReduceEmptyKind::NORMAL;
    const bool hasValidCommonMeta =
        result.scheduleMode == 1 && result.ubGatePassed &&
        result.cacheGatePassed && tilingData.usedCoreNum > 0 &&
        result.blockDim ==
            static_cast<uint32_t>(tilingData.usedCoreNum) &&
        hasWorkspace && result.workspaceSize == expectedWorkspaceSize;
    if (!isGroupTailR || !hasValidCommonMeta ||
        !HasValidGroupTailRTilingData(inputs, tilingData)) {
        BNTrainingReducePublicResult rejected;
        rejected.status = BNTrainingReducePublicStatus::TILING_FAILED;
        return rejected;
    }
    return result;
}

BNTrainingReducePublicResult ComputeBNTrainingReducePublicTiling(
    const BNTrainingReducePublicInputs& inputs)
{
    BNTrainingReducePublicResult result = ComputeAllRoutes(inputs);
    if (result.status == BNTrainingReducePublicStatus::SUCCESS &&
        result.tilingKey == 0) {
        return ComputeBNTrainingReduceBranch0Tiling(inputs);
    }
    if (result.status == BNTrainingReducePublicStatus::SUCCESS &&
        result.tilingKey == 1) {
        return ComputeBNTrainingReduceBranch1Tiling(inputs);
    }
    if (result.status == BNTrainingReducePublicStatus::SUCCESS &&
        result.tilingKey == 2) {
        return ComputeBNTrainingReduceBranch2Tiling(inputs);
    }
    if (result.status == BNTrainingReducePublicStatus::SUCCESS &&
        result.tilingKey == 4) {
        return ComputeBNTrainingReduceBranch4Tiling(inputs);
    }
    if (result.status == BNTrainingReducePublicStatus::SUCCESS &&
        result.tilingKey == 5) {
        return ComputeBNTrainingReduceBranch5Tiling(inputs);
    }
    return result;
}

} // namespace optiling
