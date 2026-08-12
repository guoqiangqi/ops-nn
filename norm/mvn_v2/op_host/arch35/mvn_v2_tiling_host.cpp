// =============================================================================
// mvn_v2_package/op_host/arch35/mvn_v2_tiling_host.cpp
// =============================================================================
//
// ROLE: Real implementations of MvnV2 public Host Tiling pure functions
//   (DESIGN §9.3–§9.8 + mvn_v2 extension). Decoupled from the CANN
//   TilingContext glue so that TilingUT (tests/tiling/test_tiling.cpp) compiles
//   against this SAME source as the real TilingFunc glue (mvn_v2_tiling_arch35.cpp)
//   — same-source UT.
//
//   Each function is a faithful translation of the DESIGN §9.x formula:
//     §9.3   ValidatePlatformParams   — 5 hardware params non-0
//     §9.4.1 ValidateInputs           — dtype→rank→axes validation
//     §9.4.2 ClassifyEmptyTensor       — EMPTY_A / EMPTY_R / non-empty
//     §9.4.3 FuseAxisFourSteps         — drop1→fuse→padLeadingA→padR
//     §9.6   ComputeUbSplit            — 3-step A/R UB factor
//     §9.7   ComputeMulticore          — fused A loop + R loop cnt
//     §9.8   ShouldUseGroup            — group trigger bool
//     ext    ComputeInvRTotal          — 1/∏(R axis sizes)
//
// CONTRACT SOURCE: docs/mvn_v2/DESIGN.md §9.3–§9.8, §9.5.2 (buffer counts),
//                  §9.10.1 (cacheBuf 16KB invariant #4).
// KEY CONSTRAINTS (mvn_v2): input x only (no scale/bias); dtype fp16/fp32 only;
//   eps default 1e-9 added on std; format NCHW 4-D; rank(x)==4.
//
// BUFFER COUNTS (§9.5.2, fixed for mvn_v2 two-pass reduce_mean):
//   DB=2 (恒启用), N_pre_reuse=1, N_pre_parallel=0, N_out=1, N_post_extra=0.
//   cacheBuf fixed 16KB (二分缓存树, invariant #4).
// =============================================================================

#include "mvn_v2_tiling_host.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace optiling {
namespace mvn_v2_host {

// ---------------------------------------------------------------------------
// Local helpers (§9 公式量纲, per DESIGN §9.6)
// ---------------------------------------------------------------------------
inline int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
inline int64_t CeilAlign(int64_t v, int64_t f) { return CeilDiv(v, f) * f; }
inline int64_t FloorAlign(int64_t v, int64_t f) { return (v / f) * f; }

inline int64_t ElemBytes(ge::DataType dt) { return (dt == ge::DT_FLOAT) ? 4 : 2; }

// Fused-pattern axis index helpers (A at even positions, R at odd; A起头+严格交替).
inline int32_t LastAIdx(int32_t axisNum) { return ((axisNum - 1) / 2) * 2; }
inline int32_t LastRIdx(int32_t axisNum) { return ((axisNum - 2) / 2) * 2 + 1; }
inline bool HasOuterA(int32_t idx) { return idx >= 2; } // 有更外的 A 轴可吸入
inline bool HasOuterR(int32_t idx) { return idx >= 3; } // 有更外的 R 轴可吸入

// Buffer counts (§9.5.2, mvn_v2 fixed).
constexpr int64_t CACHE_BUF_UB = 16 * 1024; // §9.10.1 invariant #4
constexpr int32_t DB = 2;                   // 主链路恒 DB
constexpr int32_t N_PRE_REUSE = 1;          // x 跨 pass 复用槽
constexpr int32_t N_PRE_PARALLEL = 0;       // 无并行 preIn
constexpr int32_t N_OUT = 1;                // y 单输出
constexpr int32_t N_POST_EXTRA = 0;         // mean 复用 preIn DB 槽

// ===========================================================================
// §9.3 — ValidatePlatformParams: 5 个硬件参数必须非 0 (0=ok, -1=error).
// ===========================================================================
int32_t ValidatePlatformParams(int32_t coreNum, int64_t ubSize, int64_t blockSize, int64_t cacheLineSize,
                               int64_t vectorSize)
{
    if (coreNum == 0)
        return -1;
    if (ubSize == 0)
        return -1;
    if (blockSize == 0)
        return -1;
    if (cacheLineSize == 0)
        return -1;
    if (vectorSize == 0)
        return -1;
    return 0;
}

// ===========================================================================
// §9.4.1 — ValidateInputs (顺序 dtype→rank→axes, 不可换).
//   dtype : must be fp16 or fp32 (§2.2)        → -2 if bad
//   rank  : must == 4 (§2.4)                   → -3 if bad
//   axes  : each ∈ [0, rank) (§2.4)            → -4 if out of range
//   Returns 0=pass.
// ===========================================================================
int32_t ValidateInputs(ge::DataType dtype, int32_t rank, const int64_t* axes, int32_t axesCount)
{
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT)
        return -2;
    if (rank != 4)
        return -3;
    for (int32_t i = 0; i < axesCount; ++i) {
        if (axes[i] < 0 || axes[i] >= rank)
            return -4;
    }
    return 0;
}

// ===========================================================================
// §9.4.2 — ClassifyEmptyTensor (合轴四步之前短路).
//   先标 R 轴; 任一 A 轴==0 → EMPTY_A(1); 否则任一 R 轴==0 → EMPTY_R(2);
//   否则 non-empty(0).
// ===========================================================================
int32_t ClassifyEmptyTensor(const int64_t shape[4], const int64_t* axes, int32_t axesCount)
{
    bool isR[4] = {false, false, false, false};
    for (int32_t i = 0; i < axesCount; ++i) {
        if (axes[i] >= 0 && axes[i] < 4)
            isR[axes[i]] = true;
    }
    // EMPTY_A: any non-reduce (A) axis == 0
    for (int d = 0; d < 4; ++d) {
        if (!isR[d] && shape[d] == 0)
            return 1;
    }
    // EMPTY_R: any reduce (R) axis == 0 (all A > 0 guaranteed above)
    for (int d = 0; d < 4; ++d) {
        if (isR[d] && shape[d] == 0)
            return 2;
    }
    return 0;
}

// ===========================================================================
// §9.4.3 — FuseAxisFourSteps (顺序不可换: drop1→fuse→padLeadingA→padR).
//   Fills out.axisNum / axisShape[] / axisType[] / isTailR.
// ===========================================================================
void FuseAxisFourSteps(const int64_t shape[4], const int64_t* axes, int32_t axesCount, FuseResult& out)
{
    // 标记 R 轴
    bool isR[4] = {false, false, false, false};
    for (int32_t i = 0; i < axesCount; ++i) {
        if (axes[i] >= 0 && axes[i] < 4)
            isR[axes[i]] = true;
    }

    struct RawAxis {
        int64_t size;
        bool isR;
    };

    // Step 1: DropSizeOneAxes — 删除所有 size==1 的轴;
    //   不变量: 全 1 退化(∏shape==1)时保留 1 根 A=1 占位, 列表非空.
    std::vector<RawAxis> dropped;
    for (int d = 0; d < 4; ++d) {
        if (shape[d] != 1)
            dropped.push_back({shape[d], isR[d]});
    }
    if (dropped.empty()) {
        dropped.push_back({1, false}); // 全 1 退化 → 保留 A=1
    }

    // Step 2: FuseAxis — 合并相邻同类型轴 (连续 A 乘积→1 根 A, 连续 R 乘积→1 根 R).
    std::vector<RawAxis> fused;
    for (const auto& a : dropped) {
        if (!fused.empty() && fused.back().isR == a.isR) {
            fused.back().size *= a.size;
        } else {
            fused.push_back(a);
        }
    }

    // Step 3: PadLeadingOneA — 若第 0 轴是 R, 前置 A=1 (保证最高轴必为 A).
    if (!fused.empty() && fused[0].isR) {
        fused.insert(fused.begin(), {1, false});
    }

    // Step 4: PadRIfPureA — 若仍无 R 轴:
    //   A=1 (全 1 退化) → 末尾补 R=1, pattern A→AR (tail-R);
    //   A>1 (纯 A 非全1) → 前置 [A=1, R=1], pattern A→ARA (tail-A);
    //   ⛔ A>1 时绝不能末尾补 R=1 (UB burst 塌底).
    bool hasR = false;
    for (const auto& a : fused)
        if (a.isR) {
            hasR = true;
            break;
        }
    if (!hasR) {
        if (fused.size() == 1 && fused[0].size == 1) {
            fused.push_back({1, true}); // AR (tail-R)
        } else {
            fused.insert(fused.begin(), {1, true});  // R=1
            fused.insert(fused.begin(), {1, false}); // A=1 → ARA (tail-A)
        }
    }

    // 填输出: axisType[i] 由奇偶决定 (i 偶→A=0, i 奇→R=1), 未用位置填 1/0.
    out.axisNum = static_cast<int32_t>(fused.size());
    for (int i = 0; i < MAX_PATTERN_RANK; ++i) {
        out.axisShape[i] = (i < out.axisNum) ? fused[i].size : 1;
        out.axisType[i] = (i < out.axisNum) ? (fused[i].isR ? 1 : 0) : 0;
    }
    out.isTailR = (out.axisNum % 2 == 0) ? 1 : 0; // 偶数轴→tail-R
}

// ===========================================================================
// §9.6 — ComputeUbSplit (三步: ComputeAUbFactor → ComputeRUbFactor → ExpandA).
//   填 out 的 aSplitAxisIdx / aUbFactor(/Align) / innerAProd(/Align) /
//   rSplitAxisIdx / rUbFactor(/Align) / innerRProd(/Align).
// ===========================================================================
void ComputeUbSplit(const FuseResult& pat, ge::DataType dtype, int32_t coreNum, int64_t ubSize, int64_t blockSize,
                    int64_t cacheLineSize, UbSplitResult& out)
{
    const int64_t eb = ElemBytes(dtype);
    const int64_t bsElem = blockSize / eb;             // block 对齐粒度(元素)
    const int64_t maxInnerA = cacheLineSize / eb;      // MAX_INNER_A_INIT_ELEM
    const int64_t ubAvailable = ubSize - CACHE_BUF_UB; // 先扣固定 16KB
    const int64_t bytesPerRElem = (DB * N_PRE_REUSE + N_PRE_PARALLEL) * eb + 2 * static_cast<int64_t>(sizeof(float));

    // ─── Step 1: ComputeAUbFactor ───
    // atmp 上界 (UB 内 A 维目标元素数):
    //   tail-R: min(maxInnerA, CeilDiv(totalA, coreNum))  // 下界保证多核分得动
    //   tail-A: maxInnerA                                  // burst 性能, atmp 不再降
    int32_t aLast = LastAIdx(pat.axisNum);
    int64_t totalA = 1;
    for (int k = 0; k < pat.axisNum; k += 2)
        totalA *= pat.axisShape[k];

    // ClimbA: 从最内 A 轴向外整根吸入 inner bundle, 凑 aUbFactor×innerAProdAlign ≈ atmp.
    // 修改 out 的 A 端字段. atmp 由调用方给定.
    auto climbA = [&](int64_t atmp) {
        int64_t innerAProd = 1, innerAProdAlign = 1;
        int32_t s = aLast;
        // A 端 climb: 吸入条件 axisShape[s]*innerAProdAlign < atmp 且有更外 A 轴
        while (pat.axisShape[s] * innerAProdAlign < atmp && HasOuterA(s)) {
            if (s == aLast && !pat.isTailR) {
                innerAProdAlign *= CeilAlign(pat.axisShape[s], bsElem); // 最内A+tail-A: burst对齐
            } else {
                innerAProdAlign *= pat.axisShape[s]; // 中间A或tail-R: 原大小
            }
            innerAProd *= pat.axisShape[s]; // actual 不补
            s -= 2;
        }
        // s = 被切分的 A 轴 (未整根吸入)
        int64_t aUbFactor = std::min(CeilDiv(atmp, innerAProdAlign), pat.axisShape[s]);
        int64_t aUbFactorAlign = (s == aLast && !pat.isTailR) ? CeilAlign(aUbFactor, bsElem) : aUbFactor;
        out.aSplitAxisIdx = s;
        out.aUbFactor = aUbFactor;
        out.aUbFactorAlign = aUbFactorAlign;
        out.innerAProd = innerAProd;
        out.innerAProdAlign = innerAProdAlign;
    };

    int64_t atmp;
    if (pat.isTailR) {
        atmp = std::min(maxInnerA, CeilDiv(totalA, coreNum));
    } else {
        atmp = maxInnerA;
    }
    if (atmp < 1)
        atmp = 1;
    climbA(atmp);

    // ─── Step 2: ComputeRUbFactor ───
    // aUnit = aUbFactorAlign × innerAProdAlign
    // aOnlyBytes = (N_out + N_post_extra) × aUnit × eb   (= 1 × aUnit × eb)
    // rImax = (ubAvailable - aOnlyBytes) / (aUnit × bytesPerRElem)   向下取整
    int64_t aUnit = out.aUbFactorAlign * out.innerAProdAlign;
    int64_t aOnlyBytes = (N_OUT + N_POST_EXTRA) * aUnit * eb;
    int64_t rImax = (ubAvailable - aOnlyBytes) / (aUnit * bytesPerRElem);

    int32_t rLast = LastRIdx(pat.axisNum);
    int64_t innerRProd = 1, innerRProdAlign = 1;
    int32_t rSplit = rLast;
    // R 端 climb: 吸入条件 axisShape[rSplit]*innerRProdAlign <= rImax 且有更外 R 轴
    //   (注意: R 用 <=, A 用 <)
    //   GUARD: 仅当 rSplit == pat.axisNum-1（被吸入轴是末轴、即 contiguous tail-R，
    //   stride 必为 1）时才吸入 innerR。kernel 的 strided 路径仅能处理 contiguous
    //   innerR（blockSize=innerRSize 一块覆盖）；吸入非末轴 R（如 axes=[0,2] 的 H，
    //   末轴是 W=A）会形成 non-contiguous innerR，kernel blockSize=1 且无 innerR
    //   循环 → 仅覆盖首元素（h=0），75% 输出固化为 1.0。非 tail-R 时 rSplit 保持
    //   rLast，外层 R 由 DecodeOuterR 处理、最内 R 由 strided 循环逐元素覆盖。
    while (rSplit == pat.axisNum - 1 && pat.axisShape[rSplit] * innerRProdAlign <= rImax && HasOuterR(rSplit)) {
        if (rSplit == rLast && pat.isTailR) {
            innerRProdAlign *= CeilAlign(pat.axisShape[rSplit], bsElem); // 最内R+tail-R: burst对齐
        } else {
            innerRProdAlign *= pat.axisShape[rSplit]; // 中间R或tail-A: 原大小
        }
        innerRProd *= pat.axisShape[rSplit];
        rSplit -= 2;
    }
    int64_t rUbFactor = std::min(rImax / innerRProdAlign, pat.axisShape[rSplit]);
    // FloorAlign 守卫 (仅 tail-R + 最内 R + 多 chunk): UB 行 stride 向下对齐 block
    if (pat.isTailR && rSplit == rLast && rUbFactor < pat.axisShape[rSplit]) {
        rUbFactor = FloorAlign(rUbFactor, bsElem);
    }
    int64_t rUbFactorAlign = (pat.isTailR && rSplit == rLast) ? CeilAlign(rUbFactor, bsElem) : rUbFactor;
    out.rSplitAxisIdx = rSplit;
    out.rUbFactor = rUbFactor;
    out.rUbFactorAlign = rUbFactorAlign;
    out.innerRProd = innerRProd;
    out.innerRProdAlign = innerRProdAlign;

    // ─── Step 3: ExpandAIfRFullyLoaded ───
    // R 全载 (rUbFactor == axisShape[rSplit] 且无更外 R 轴) → UB 剩余全给 A, 重做 ClimbA.
    if (rUbFactor == pat.axisShape[rSplit] && !HasOuterR(rSplit)) {
        int64_t coeff = rUbFactorAlign * innerRProdAlign * bytesPerRElem + (N_OUT + N_POST_EXTRA) * eb;
        int64_t atmpNew = ubAvailable / coeff;
        // cacheBuf 硬约束 (needs_bisection=true): aTotal ≤ cacheBufUbSize/sizeof(float) = 4096
        atmpNew = std::min(atmpNew, CACHE_BUF_UB / static_cast<int64_t>(sizeof(float)));
        if (atmpNew > atmp)
            climbA(atmpNew);
    }
}

// ===========================================================================
// §9.7 — ComputeMulticore (ComputeFusedALoopSplit + ComputeRLoopCnt).
//   填 out 的 aLoopCntTotal / aSplitChunkCnt / aBigCoreLoopCnt /
//   aSmallCoreLoopCnt / aBigCoreCnt / usedCoreNum / rLoopCntTotal.
// ===========================================================================
void ComputeMulticore(const FuseResult& pat, const UbSplitResult& split, int32_t coreNum, MulticoreResult& out)
{
    // ComputeFusedALoopSplit — 外层 A loop fuse 成线性计数, 按 coreNum 大小核均衡.
    int64_t aSplitChunkCnt = CeilDiv(pat.axisShape[split.aSplitAxisIdx], split.aUbFactor);
    int64_t outerAProd = 1;
    for (int k = 0; k < split.aSplitAxisIdx; k += 2)
        outerAProd *= pat.axisShape[k];
    int64_t aLoopCntTotal = outerAProd * aSplitChunkCnt;

    // 大小核均衡 (最大负载差 ≤ 1):
    //   前 aBigCoreCnt 核 aBigCoreLoopCnt (= small+1); 其余核 aSmallCoreLoopCnt.
    int64_t aSmall = aLoopCntTotal / coreNum;
    int64_t aBigCnt = aLoopCntTotal % coreNum;
    int64_t aBigLoop = aSmall + (aBigCnt > 0 ? 1 : 0);
    int32_t usedCoreNum = (aSmall > 0) ? coreNum : static_cast<int32_t>(aBigCnt);

    // ComputeRLoopCnt — 外层 R loop 扁平化.
    int64_t outerRProd = 1;
    for (int k = 1; k < split.rSplitAxisIdx; k += 2)
        outerRProd *= pat.axisShape[k];
    int64_t rLoopCntTotal = outerRProd * CeilDiv(pat.axisShape[split.rSplitAxisIdx], split.rUbFactor);

    out.aLoopCntTotal = aLoopCntTotal;
    out.aSplitChunkCnt = aSplitChunkCnt;
    out.aBigCoreLoopCnt = aBigLoop;
    out.aSmallCoreLoopCnt = aSmall;
    out.aBigCoreCnt = static_cast<int32_t>(aBigCnt);
    out.usedCoreNum = usedCoreNum;
    out.rLoopCntTotal = rLoopCntTotal;
}

// ===========================================================================
// §9.8 — ShouldUseGroup: A 用不满核 && R 有并行度 → group.
//   aOuter > coreNum/2 → 0 (A 够分核, 走 normal)
//   rOuter <= 1        → 0 (R 无并行度, 走 normal)
//   否则 → 1 (group)
// ===========================================================================
int32_t ShouldUseGroup(int64_t aOuter, int64_t rOuter, int32_t coreNum)
{
    if (aOuter > coreNum / 2)
        return 0;
    if (rOuter <= 1)
        return 0;
    return 1;
}

// ===========================================================================
// mvn_v2 extension — ComputeInvRTotal = 1.0f / ∏(R 轴 size).
//   两次 reduce_mean 共享同一 invRTotal (axes 相同 → R_total 相同).
//   无 R 轴 → 0.0f.
// ===========================================================================
float ComputeInvRTotal(const FuseResult& pat)
{
    int64_t rTotal = 1;
    for (int k = 1; k < pat.axisNum; k += 2)
        rTotal *= pat.axisShape[k];
    if (rTotal == 0)
        return 0.0f;
    return 1.0f / static_cast<float>(rTotal);
}

// ===========================================================================
// Branch-0 (normal-tail-R) — full branch tiling pipeline (DESIGN-BRANCH-0.md §2).
//   Entry conditions (verified by caller): non-empty tensor, fused pattern is
//   tail-R (even axisNum, AR/ARAR), ShouldUseGroup returns false.
//   Orchestrates: FuseAxisFourSteps → ComputeUbSplit(tail-R) → ComputeMulticore
//   → ComputeUbSizes → fill MvnV2TilingData (rGroupCnt=0, normal path).
//   Returns 0=ok, negative=error.
//
//   This is a faithful orchestration of the §9 public functions (fuse → ubSplit
//   → multicore → invRTotal) plus inline UB-size / stride computation (§9.10.1
//   / §9.4.3 post-fuse strides). The §9 public functions already encode the
//   tail-R specialization (isTailR=true → aUbFactorAlign=aUbFactor for mid-A,
//   rUbFactorAlign=CeilAlign for burst-tail R, FloorAlign guard, cacheBuf ≤4096).
// ===========================================================================
int32_t ComputeBranch0Tiling(const Mvnv2TilingInputs& in, MvnV2TilingData& out)
{
    // ─── Step 1: Four-step axis fuse (§9.4.3 / DESIGN-BRANCH-0.md §0) ───
    //   drop1 → fuse → padLeadingA → padR (order fixed).
    //   Fills pat.axisNum / axisShape[] / axisType[] / isTailR.
    FuseResult pat;
    FuseAxisFourSteps(in.shape, in.axes, in.axesCount, pat);

    // ─── Step 2: Three-step UB split (§2.2, tail-R specialized) ───
    //   ComputeAUbFactor → ComputeRUbFactor → ExpandAIfRFullyLoaded.
    //   tail-R: aUbFactorAlign = aUbFactor (mid-A, no block align);
    //           rUbFactorAlign = CeilAlign(rUbFactor, bsElem) (burst tail).
    UbSplitResult sp;
    ComputeUbSplit(pat, in.dtype, in.coreNum, in.ubSize, in.blockSize, in.cacheLineSize, sp);

    // ─── Step 3: Multicore split (§2.1, A-direction 1D fused aLoop) ───
    //   ComputeFusedALoopSplit (big/small core balance, diff ≤ 1) + ComputeRLoopCnt.
    MulticoreResult mc;
    ComputeMulticore(pat, sp, in.coreNum, mc);

    // ─── Step 4: UB buffer sizes (§4.3 / §9.10.1) ───
    //   unit = aUbFactorAlign × innerAProdAlign × rUbFactorAlign × innerRProdAlign
    //   preReduceUbSize  = CeilAlign(unit × sizeof(D_T), blockSize)
    //   tmpBufUbSize     = CeilAlign(unit × sizeof(float), blockSize)
    //   postReduceUbSize = CeilAlign(aUbFactorAlign × innerAProdAlign × sizeof(D_T), blockSize)
    //   cacheBufUbSize   = 16384 (fixed, invariant #4)
    const int64_t eb = ElemBytes(in.dtype);
    const int64_t unit = sp.aUbFactorAlign * sp.innerAProdAlign * sp.rUbFactorAlign * sp.innerRProdAlign;
    const int64_t preReduceUbSize = CeilAlign(unit * eb, in.blockSize);
    const int64_t tmpBufUbSize = CeilAlign(unit * static_cast<int64_t>(sizeof(float)), in.blockSize);
    const int64_t postReduceUbSize = CeilAlign(sp.aUbFactorAlign * sp.innerAProdAlign * eb, in.blockSize);

    // ─── Step 5: axisStride (row-major, §9.4.3 post-fuse) ───
    //   stride[i] = ∏(axisShape[j], j > i); stride[axisNum-1] = 1; unused = 0.
    int64_t stride[MAX_PATTERN_RANK];
    for (int i = 0; i < MAX_PATTERN_RANK; ++i)
        stride[i] = 0;
    if (pat.axisNum > 0) {
        stride[pat.axisNum - 1] = 1;
        for (int i = pat.axisNum - 2; i >= 0; --i) {
            stride[i] = stride[i + 1] * pat.axisShape[i + 1];
        }
    }

    // ─── Step 6: invRTotal = 1/∏(R axis sizes) (§9.4.3 post-fuse) ───
    //   Two reduce_mean passes share the same invRTotal (axes identical → R_total identical).
    const float invRTotal = ComputeInvRTotal(pat);

    // ─── Fill MvnV2TilingData (§7.1 field set, rGroupCnt=0 normal path) ───
    //   Pattern
    out.axisNum = pat.axisNum;
    for (int i = 0; i < MAX_PATTERN_RANK; ++i) {
        out.axisShape[i] = pat.axisShape[i];
        out.axisStride[i] = stride[i];
    }
    //   Multicore
    out.aLoopCntTotal = mc.aLoopCntTotal;
    out.aSplitChunkCnt = mc.aSplitChunkCnt;
    out.aBigCoreLoopCnt = mc.aBigCoreLoopCnt;
    out.aSmallCoreLoopCnt = mc.aSmallCoreLoopCnt;
    out.aBigCoreCnt = mc.aBigCoreCnt;
    out.usedCoreNum = mc.usedCoreNum;
    //   UB split
    out.aSplitAxisIdx = sp.aSplitAxisIdx;
    out.rSplitAxisIdx = sp.rSplitAxisIdx;
    out.aUbFactor = sp.aUbFactor;
    out.aUbFactorAlign = sp.aUbFactorAlign;
    out.rUbFactor = sp.rUbFactor;
    out.rUbFactorAlign = sp.rUbFactorAlign;
    out.innerAProd = sp.innerAProd;
    out.innerAProdAlign = sp.innerAProdAlign;
    out.innerRProd = sp.innerRProd;
    out.innerRProdAlign = sp.innerRProdAlign;
    //   R loop
    out.rLoopCntTotal = mc.rLoopCntTotal;
    //   UB sizes
    out.preReduceUbSize = preReduceUbSize;
    out.postReduceUbSize = postReduceUbSize;
    out.tmpBufUbSize = tmpBufUbSize;
    out.cacheBufUbSize = CACHE_BUF_UB;
    //   Group (normal: no group)
    out.rGroupCnt = 0;
    //   mvn_v2 extension (eps on std, fp32 domain)
    out.invRTotal = invRTotal;
    out.eps = static_cast<float>(in.eps);

    return 0;
}

// ===========================================================================
// Branch-1 (normal-tail-A) — full branch tiling pipeline (DESIGN-BRANCH-1.md §2).
//   Entry conditions (verified by caller): non-empty tensor, fused pattern is
//   tail-A (odd axisNum, ARA/ARARA), ShouldUseGroup returns false.
//   Orchestrates: FuseAxisFourSteps → ComputeUbSplit(tail-A) → ComputeMulticore
//   → ComputeUbSizes → fill MvnV2TilingData (rGroupCnt=0, normal path).
//   Returns 0=ok, negative=error.
//
//   This is a faithful orchestration of the §9 public functions (fuse → ubSplit
//   → multicore → invRTotal) plus inline UB-size / stride computation (§9.10.1
//   / §9.4.3 post-fuse strides). The §9 public functions already encode the
//   tail-A specialization (isTailR=false → atmp=maxInnerA 不降,
//   aUbFactorAlign=CeilAlign(.,bsElem) when aSplit==LastA (burst tail A),
//   rUbFactorAlign=rUbFactor (R 非 burst tail, 不 CeilAlign), 无 FloorAlign 守卫,
//   cacheBuf ≤ 4096).
//
//   KEY CONSTRAINTS (mvn_v2): input x only (no scale/bias/affine); dtype fp16/fp32
//   only; eps added on std (std+eps, not var+eps); TilingData has NO hasScale/
//   hasBias fields; rGroupCnt=0 (normal path, no group 2D split).
// ===========================================================================
int32_t ComputeBranch1Tiling(const Mvnv2TilingInputs& in, MvnV2TilingData& out)
{
    // ─── Step 1: Four-step axis fuse (§9.4.3 / DESIGN-BRANCH-1.md §0) ───
    //   drop1 → fuse → padLeadingA → padR (order fixed).
    //   Fills pat.axisNum / axisShape[] / axisType[] / isTailR.
    //   tail-A: axisNum is odd (ARA/ARARA), pat.isTailR=false.
    FuseResult pat;
    FuseAxisFourSteps(in.shape, in.axes, in.axesCount, pat);

    // ─── Step 2: Three-step UB split (§2.2, tail-A specialized) ───
    //   ComputeAUbFactor → ComputeRUbFactor → ExpandAIfRFullyLoaded.
    //   tail-A: atmp = maxInnerA (不降, burst 性能);
    //           aUbFactorAlign = CeilAlign(.,bsElem) when aSplit==LastA (burst tail A);
    //           rUbFactorAlign = rUbFactor (R 非 burst tail, 不 CeilAlign);
    //           无 FloorAlign 守卫 (tail-A 专属).
    UbSplitResult sp;
    ComputeUbSplit(pat, in.dtype, in.coreNum, in.ubSize, in.blockSize, in.cacheLineSize, sp);

    // ─── Step 3: Multicore split (§2.1, A-direction 1D fused aLoop) ───
    //   ComputeFusedALoopSplit (big/small core balance, diff ≤ 1) + ComputeRLoopCnt.
    MulticoreResult mc;
    ComputeMulticore(pat, sp, in.coreNum, mc);

    // ─── Step 4: UB buffer sizes (§4.3 / §9.10.1) ───
    //   unit = aUbFactorAlign × innerAProdAlign × rUbFactorAlign × innerRProdAlign
    //   preReduceUbSize  = CeilAlign(unit × sizeof(D_T), blockSize)
    //   tmpBufUbSize     = CeilAlign(unit × sizeof(float), blockSize)
    //   postReduceUbSize = CeilAlign(aUbFactorAlign × innerAProdAlign × sizeof(D_T), blockSize)
    //   cacheBufUbSize   = 16384 (fixed, invariant #4)
    const int64_t eb = ElemBytes(in.dtype);
    const int64_t unit = sp.aUbFactorAlign * sp.innerAProdAlign * sp.rUbFactorAlign * sp.innerRProdAlign;
    const int64_t preReduceUbSize = CeilAlign(unit * eb, in.blockSize);
    const int64_t tmpBufUbSize = CeilAlign(unit * static_cast<int64_t>(sizeof(float)), in.blockSize);
    const int64_t postReduceUbSize = CeilAlign(sp.aUbFactorAlign * sp.innerAProdAlign * eb, in.blockSize);

    // ─── Step 5: axisStride (row-major, §9.4.3 post-fuse) ───
    //   stride[i] = ∏(axisShape[j], j > i); stride[axisNum-1] = 1; unused = 0.
    int64_t stride[MAX_PATTERN_RANK];
    for (int i = 0; i < MAX_PATTERN_RANK; ++i)
        stride[i] = 0;
    if (pat.axisNum > 0) {
        stride[pat.axisNum - 1] = 1;
        for (int i = pat.axisNum - 2; i >= 0; --i) {
            stride[i] = stride[i + 1] * pat.axisShape[i + 1];
        }
    }

    // ─── Step 6: invRTotal = 1/∏(R axis sizes) (§9.4.3 post-fuse) ───
    //   Two reduce_mean passes share the same invRTotal (axes identical → R_total identical).
    const float invRTotal = ComputeInvRTotal(pat);

    // ─── Fill MvnV2TilingData (§7.1 field set, rGroupCnt=0 normal path) ───
    //   ⛔ 无 hasScale / hasBias (mvn_v2 无 affine); eps 加在 std 上 (std+eps, fp32 域).
    //   Pattern
    out.axisNum = pat.axisNum;
    for (int i = 0; i < MAX_PATTERN_RANK; ++i) {
        out.axisShape[i] = pat.axisShape[i];
        out.axisStride[i] = stride[i];
    }
    //   Multicore
    out.aLoopCntTotal = mc.aLoopCntTotal;
    out.aSplitChunkCnt = mc.aSplitChunkCnt;
    out.aBigCoreLoopCnt = mc.aBigCoreLoopCnt;
    out.aSmallCoreLoopCnt = mc.aSmallCoreLoopCnt;
    out.aBigCoreCnt = mc.aBigCoreCnt;
    out.usedCoreNum = mc.usedCoreNum;
    //   UB split
    out.aSplitAxisIdx = sp.aSplitAxisIdx;
    out.rSplitAxisIdx = sp.rSplitAxisIdx;
    out.aUbFactor = sp.aUbFactor;
    out.aUbFactorAlign = sp.aUbFactorAlign;
    out.rUbFactor = sp.rUbFactor;
    out.rUbFactorAlign = sp.rUbFactorAlign;
    out.innerAProd = sp.innerAProd;
    out.innerAProdAlign = sp.innerAProdAlign;
    out.innerRProd = sp.innerRProd;
    out.innerRProdAlign = sp.innerRProdAlign;
    //   R loop
    out.rLoopCntTotal = mc.rLoopCntTotal;
    //   UB sizes
    out.preReduceUbSize = preReduceUbSize;
    out.postReduceUbSize = postReduceUbSize;
    out.tmpBufUbSize = tmpBufUbSize;
    out.cacheBufUbSize = CACHE_BUF_UB;
    //   Group (normal: no group)
    out.rGroupCnt = 0;
    //   mvn_v2 extension (eps on std, fp32 domain)
    out.invRTotal = invRTotal;
    out.eps = static_cast<float>(in.eps);

    return 0;
}

// ===========================================================================
// Branch-2 (empty) — empty tensor short-circuit (DESIGN-BRANCH-2.md §2).
//   Entry condition (verified by caller): any dim == 0, short-circuits BEFORE
//   the four-step fuse (DESIGN §9.4.2). Internally classifies EMPTY_A / EMPTY_R
//   via ClassifyEmptyTensor (§9.4.2) and fills MvnV2TilingData per §7.4.
//
//   EMPTY_A (∃ A axis == 0):
//     usedCoreNum = 0; axisNum = 0; eps passthrough; invRTotal = 0; rest 0.
//     Glue sets SetBlockDim(1); kernel全核早退 (if blockIdx >= 0 return).
//
//   EMPTY_R (∃ R axis == 0 && ∀ A > 0):
//     aTotal = ∏(A axis sizes)  (empty product = 1 if no A axes, e.g. axes=[0,1,2,3])
//     bytes_per_chunk_unit = N_out×sizeof(D_T) + N_tmp×sizeof(float) = sizeof(D_T)
//       (N_out=1, N_tmp=0: NaN direct D_T, no fp32 intermediate, §10.9.7)
//     per_chunk_elems_natural = ubSize / bytes_per_chunk_unit (empty 不扣 cacheBuf 16KB)
//     max_buf_dtype_size = sizeof(D_T) (N_tmp=0)
//     per_chunk_elems_by_64KB = 65536 / max_buf_dtype_size
//     max_ub_factor = min(per_chunk_elems_natural, per_chunk_elems_by_64KB)
//     aUbFactor = min(max(min_a_per_core=4096/eb, prefer_multi=aTotal/coreNum), max_ub_factor)
//     aUbFactor = min(aUbFactor, aTotal)                // aTotal 兜底
//     big/small core balance (§9.7):
//       aLoopCntTotal = CeilDiv(aTotal, aUbFactor)
//       aSmallCoreLoopCnt = aLoopCntTotal / coreNum
//       aBigCoreCnt = aLoopCntTotal % coreNum
//       aBigCoreLoopCnt = aSmallCoreLoopCnt + (aBigCoreCnt>0 ? 1 : 0)
//       usedCoreNum = (aSmallCoreLoopCnt>0) ? coreNum : aBigCoreCnt
//     postReduceUbSize = CeilAlign(aUbFactor × sizeof(D_T), blockSize)
//     tmpBufUbSize = 0 (N_tmp=0)
//     axisShape[0] = aTotal (§7.4 EMPTY_R remapping)
//     eps passthrough (empty不读,保持字段一致); invRTotal=0 (R_total=0, not consumed)
//     rGroupCnt = 0 (empty no group)
//
//   Returns 0=ok.
//   KEY CONSTRAINTS (mvn_v2): input x only; dtype fp16/fp32; eps on std
//   (empty不读); TilingData NO hasScale/hasBias; rGroupCnt=0.
// ===========================================================================
int32_t ComputeBranch2Tiling(const Mvnv2TilingInputs& in, MvnV2TilingData& out)
{
    // Clear all fields (§7.4: EMPTY_A/EMPTY_R rest fields = 0, kernel不读).
    std::memset(&out, 0, sizeof(out));

    // ─── Classify EMPTY_A / EMPTY_R (§9.4.2, before four-step fuse) ───
    int32_t kind = ClassifyEmptyTensor(in.shape, in.axes, in.axesCount);

    // eps passthrough (empty不读,保持字段一致, §7.4)
    out.eps = static_cast<float>(in.eps);
    // invRTotal = 0 (R_total 不算; EMPTY_R R_total=0 走 NaN 固化不读 invRTotal, §7.4)
    out.invRTotal = 0.0f;
    // rGroupCnt = 0 (empty no group, §7.4)
    out.rGroupCnt = 0;

    if (kind == 1) {
        // ─── EMPTY_A: usedCoreNum=0, axisNum=0, rest 0 (§2.1) ───
        // kernel: SetBlockDim(1) by glue; if (blockIdx >= usedCoreNum_=0) return; 全核早退
        out.usedCoreNum = 0;
        out.axisNum = 0;
        return 0;
    }

    // ─── EMPTY_R (kind == 2): single-buf 64KB cap + 4 constraints + balance (§2.2) ───
    // A/R axis classification (reuse ClassifyEmptyTensor's logic inline for isR)
    bool isR[4] = {false, false, false, false};
    for (int32_t i = 0; i < in.axesCount; ++i) {
        if (in.axes[i] >= 0 && in.axes[i] < 4)
            isR[in.axes[i]] = true;
    }

    // aTotal = ∏(A axis sizes). EMPTY_R premise: ∀A > 0 → aTotal > 0.
    // No A axes (e.g. axes=[0,1,2,3] → all R) → aTotal = 1 (empty product).
    int64_t aTotal = 1;
    for (int d = 0; d < 4; ++d) {
        if (!isR[d])
            aTotal *= in.shape[d];
    }
    if (aTotal < 1)
        aTotal = 1; // defensive (empty product = 1)

    const int64_t eb = ElemBytes(in.dtype);

    // max_ub_factor (single-buf 64KB cap, §2.2)
    constexpr int64_t MAX_SINGLE_UB_BYTES = 65536;
    constexpr int64_t N_OUT = 1;
    constexpr int64_t N_TMP = 0; // NaN direct D_T, no fp32 intermediate (§10.9.7)
    const int64_t bytes_per_chunk_unit = N_OUT * eb + N_TMP * static_cast<int64_t>(sizeof(float)); // = eb
    const int64_t per_chunk_elems_natural = in.ubSize / bytes_per_chunk_unit;
    const int64_t max_buf_dtype_size = (N_TMP > 0) ? std::max(eb, static_cast<int64_t>(sizeof(float))) : eb;
    const int64_t per_chunk_elems_by_64KB = MAX_SINGLE_UB_BYTES / max_buf_dtype_size;
    const int64_t max_ub_factor = std::min(per_chunk_elems_natural, per_chunk_elems_by_64KB);

    // Four constraints (§2.2)
    constexpr int64_t MIN_A_PER_CORE_BYTES = 4096;
    const int64_t min_a_per_core = CeilDiv(MIN_A_PER_CORE_BYTES, eb);                    // (a) 4KB 下界
    const int64_t prefer_multi = CeilDiv(aTotal, in.coreNum);                            // (b) 优先多核
    int64_t aUbFactor = std::min(std::max(min_a_per_core, prefer_multi), max_ub_factor); // (c)
    aUbFactor = std::min(aUbFactor, aTotal);                                             // (d) aTotal 兜底
    if (aUbFactor < 1)
        aUbFactor = 1;

    // Big/small core balance (§2.2 / DESIGN §9.7)
    const int64_t aLoopCntTotal = CeilDiv(aTotal, aUbFactor);
    const int64_t aSmallCoreLoopCnt = aLoopCntTotal / in.coreNum;
    const int64_t aBigCoreCnt = aLoopCntTotal % in.coreNum;
    const int64_t aBigCoreLoopCnt = aSmallCoreLoopCnt + (aBigCoreCnt > 0 ? 1 : 0);
    const int32_t usedCoreNum = (aSmallCoreLoopCnt > 0) ? in.coreNum : static_cast<int32_t>(aBigCoreCnt);

    // postReduceUbSize (§4 buffer size, N_tmp=0 → outBuf only)
    const int64_t postReduceUbSize = CeilAlign(aUbFactor * eb, in.blockSize);
    // tmpBufUbSize = 0 (N_tmp=0, NaN direct D_T)

    // ─── Fill MvnV2TilingData (§7.4 EMPTY_R field remapping) ───
    out.axisNum = 0;           // 不进合轴
    out.axisShape[0] = aTotal; // §7.4 EMPTY_R: axisShape[0]=aTotal
    out.aUbFactor = aUbFactor;
    out.aBigCoreCnt = static_cast<int32_t>(aBigCoreCnt);
    out.aBigCoreLoopCnt = aBigCoreLoopCnt;
    out.aSmallCoreLoopCnt = aSmallCoreLoopCnt;
    out.usedCoreNum = usedCoreNum;
    out.postReduceUbSize = postReduceUbSize;
    out.tmpBufUbSize = 0; // N_tmp=0
    // eps / invRTotal / rGroupCnt already set above
    return 0;
}

// ===========================================================================
// Branch-3 (group-tail-R) — group 2D split tiling (DESIGN-BRANCH-3.md §2).
//   Entry conditions (verified by caller): non-empty, fused pattern tail-R,
//   ShouldUseGroup(aLoopCntTotal, rLoopCntTotal, coreNum) == true.
//
//   Orchestrates: FuseAxisFourSteps → ComputeUbSplit(tail-R, Phase 1 reuse
//   normal) → ComputeMulticore → ComputeGroupSplit (A×R 2D 分核) → ubSizes
//   → strides → invRTotal → fill MvnV2TilingData.
//
//   Phase 1 fields = branch-0 (normal tail-R) — fuse/ubsplit/multicore/ubsizes
//   identical (Phase 1 ComputePass reuses normal bisection skeleton).
//   Group overrides (§2.1 ComputeGroupSplit):
//     usedCoreNum = numBlocks (2D 分核, replaces normal 1D balance)
//     rGroupCnt   = numBlocks / aLoopCntTotal (> 0, Phase 2 R 维大小)
//     aBigCoreLoopCnt=1, aSmallCoreLoopCnt=1, aBigCoreCnt=0 (aPerCore=1 恒成立)
//   Phase 2 aUbFactorPhase2 derived in-kernel (NOT a TilingData field).
//
//   Returns 0=ok.
//   KEY CONSTRAINTS (mvn_v2): input x only (no scale/bias/affine); dtype
//   fp16/fp32 only; eps added on std (std+eps, not var+eps); TilingData NO
//   hasScale/hasBias.
// ===========================================================================
int32_t ComputeBranch3Tiling(const Mvnv2TilingInputs& in, MvnV2TilingData& out)
{
    // ─── Step 1: Four-step axis fuse (§9.4.3 / DESIGN-BRANCH-3.md §0) ───
    //   tail-R: axisNum is even (AR/ARAR), pat.isTailR=true.
    FuseResult pat;
    FuseAxisFourSteps(in.shape, in.axes, in.axesCount, pat);

    // ─── Step 2: Three-step UB split (§2.2, Phase 1 reuse normal tail-R) ───
    //   ComputeAUbFactor → ComputeRUbFactor → ExpandAIfRFullyLoaded.
    //   tail-R: aUbFactorAlign = aUbFactor (mid-A); rUbFactorAlign = CeilAlign
    //   (burst tail); FloorAlign guard; cacheBuf ≤ 4096.
    UbSplitResult sp;
    ComputeUbSplit(pat, in.dtype, in.coreNum, in.ubSize, in.blockSize, in.cacheLineSize, sp);

    // ─── Step 3: Multicore split (§9.7, Phase 1 A/R loop counts) ───
    //   aLoopCntTotal / rLoopCntTotal are the Phase 1 outer-loop totals; the
    //   group 2D split (Step 4) layers on top, partitioning totalOuter across
    //   cores. aBigCoreLoopCnt / aSmallCoreLoopCnt / aBigCoreCnt from the normal
    //   balance are NOT used in group (aPerCore=1); overwritten in Step 5.
    MulticoreResult mc;
    ComputeMulticore(pat, sp, in.coreNum, mc);

    // ─── Step 4: ComputeGroupSplit — A×R 2D 分核 (§2.1, group-specific) ───
    //   totalOuter = aLoopCntTotal × rLoopCntTotal
    //   perCoreNum = CeilDiv(totalOuter, coreNum)
    //   numBlocks  = CeilDiv(totalOuter, perCoreNum), aligned to aLoopCntTotal
    //                (CeilAlign if ≤ coreNum, else FloorAlign)
    //   usedCoreNum = numBlocks; rGroupCnt = numBlocks / aLoopCntTotal
    const int64_t totalOuter = mc.aLoopCntTotal * mc.rLoopCntTotal;
    int64_t perCoreNum = CeilDiv(totalOuter, in.coreNum);
    if (perCoreNum < 1)
        perCoreNum = 1;
    int64_t numBlocks = CeilDiv(totalOuter, perCoreNum);
    int64_t ceilAligned = CeilAlign(numBlocks, mc.aLoopCntTotal);
    int64_t floorAligned = FloorAlign(numBlocks, mc.aLoopCntTotal);
    if (ceilAligned <= in.coreNum) {
        numBlocks = ceilAligned;
    } else {
        numBlocks = floorAligned;
    }
    // Defensive guards (valid group triggers should not hit these)
    if (numBlocks < mc.aLoopCntTotal)
        numBlocks = mc.aLoopCntTotal;
    if (numBlocks > in.coreNum) {
        numBlocks = (numBlocks / mc.aLoopCntTotal) * mc.aLoopCntTotal;
    }
    if (numBlocks < mc.aLoopCntTotal)
        numBlocks = mc.aLoopCntTotal;
    const int64_t rGroupCnt = numBlocks / mc.aLoopCntTotal;
    // aPerCore = 1 (numBlocks aligned to aLoopCntTotal → each core 1 aGroup)
    const int64_t aBigCoreLoopCntGrp = 1;
    const int64_t aSmallCoreLoopCntGrp = 1;
    const int32_t aBigCoreCntGrp = 0;

    // ─── Step 5: UB buffer sizes (§4.3 / §9.10.1, Phase 1 same as branch-0) ───
    const int64_t eb = ElemBytes(in.dtype);
    const int64_t unit = sp.aUbFactorAlign * sp.innerAProdAlign * sp.rUbFactorAlign * sp.innerRProdAlign;
    const int64_t preReduceUbSize = CeilAlign(unit * eb, in.blockSize);
    const int64_t tmpBufUbSize = CeilAlign(unit * static_cast<int64_t>(sizeof(float)), in.blockSize);
    const int64_t postReduceUbSize = CeilAlign(sp.aUbFactorAlign * sp.innerAProdAlign * eb, in.blockSize);

    // ─── Step 6: axisStride (row-major, §9.4.3 post-fuse) ───
    int64_t stride[MAX_PATTERN_RANK];
    for (int i = 0; i < MAX_PATTERN_RANK; ++i)
        stride[i] = 0;
    if (pat.axisNum > 0) {
        stride[pat.axisNum - 1] = 1;
        for (int i = pat.axisNum - 2; i >= 0; --i) {
            stride[i] = stride[i + 1] * pat.axisShape[i + 1];
        }
    }

    // ─── Step 7: invRTotal = 1/∏(R axis sizes) (§9.4.3 post-fuse) ───
    const float invRTotal = ComputeInvRTotal(pat);

    // ─── Fill MvnV2TilingData (§7.1 field set, group path) ───
    //   ⛔ 无 hasScale / hasBias (mvn_v2 无 affine); eps 加在 std 上 (std+eps, fp32 域).
    //   Pattern
    out.axisNum = pat.axisNum;
    for (int i = 0; i < MAX_PATTERN_RANK; ++i) {
        out.axisShape[i] = pat.axisShape[i];
        out.axisStride[i] = stride[i];
    }
    //   Multicore (group overrides: aLoopCntTotal/aSplitChunkCnt unchanged;
    //   big/small core degenerate aPerCore=1; usedCoreNum=numBlocks 2D split)
    out.aLoopCntTotal = mc.aLoopCntTotal;
    out.aSplitChunkCnt = mc.aSplitChunkCnt;
    out.aBigCoreLoopCnt = aBigCoreLoopCntGrp;
    out.aSmallCoreLoopCnt = aSmallCoreLoopCntGrp;
    out.aBigCoreCnt = aBigCoreCntGrp;
    out.usedCoreNum = static_cast<int32_t>(numBlocks);
    //   UB split (Phase 1, same as branch-0)
    out.aSplitAxisIdx = sp.aSplitAxisIdx;
    out.rSplitAxisIdx = sp.rSplitAxisIdx;
    out.aUbFactor = sp.aUbFactor;
    out.aUbFactorAlign = sp.aUbFactorAlign;
    out.rUbFactor = sp.rUbFactor;
    out.rUbFactorAlign = sp.rUbFactorAlign;
    out.innerAProd = sp.innerAProd;
    out.innerAProdAlign = sp.innerAProdAlign;
    out.innerRProd = sp.innerRProd;
    out.innerRProdAlign = sp.innerRProdAlign;
    //   R loop (Phase 1 total, unchanged — partitioned among rGroups at kernel runtime)
    out.rLoopCntTotal = mc.rLoopCntTotal;
    //   UB sizes (Phase 1, same as branch-0)
    out.preReduceUbSize = preReduceUbSize;
    out.postReduceUbSize = postReduceUbSize;
    out.tmpBufUbSize = tmpBufUbSize;
    out.cacheBufUbSize = CACHE_BUF_UB;
    //   Group (branch-3: rGroupCnt > 0, Phase 2 R 维大小)
    out.rGroupCnt = rGroupCnt;
    //   mvn_v2 extension (eps on std, fp32 domain)
    out.invRTotal = invRTotal;
    out.eps = static_cast<float>(in.eps);

    return 0;
}

// ===========================================================================
// Branch-4 (group-tail-A) — group 2D split tiling (DESIGN-BRANCH-4.md §2).
//   Entry conditions (verified by caller): non-empty, fused pattern tail-A
//   (odd axisNum, ARA/ARARA), ShouldUseGroup(aLoopCntTotal, rLoopCntTotal,
//   coreNum) == true.
//
//   Structure identical to branch-3 (group-tail-R): FuseAxisFourSteps →
//   ComputeUbSplit (tail-A via pat.isTailR=false) → ComputeMulticore →
//   ComputeGroupSplit (A×R 2D 分核) → ubSizes → strides → invRTotal → fill
//   MvnV2TilingData. The tail-A specialization is handled inside ComputeUbSplit:
//     atmp = maxInnerA (不降, burst 性能)
//     aUbFactorAlign = CeilAlign(., bsElem) when aSplit==LastA (burst tail A)
//     rUbFactorAlign = rUbFactor (R 非 burst tail, 不 CeilAlign)
//     无 FloorAlign 守卫 (tail-A 专属)
//
//   Group overrides (§2.1 ComputeGroupSplit):
//     usedCoreNum = numBlocks; rGroupCnt = numBlocks / aLoopCntTotal (> 0)
//     aBigCoreLoopCnt=1, aSmallCoreLoopCnt=1, aBigCoreCnt=0 (aPerCore=1)
//
//   Returns 0=ok.
//   KEY CONSTRAINTS (mvn_v2): input x only (no scale/bias/affine); dtype
//   fp16/fp32 only; eps added on std (std+eps, not var+eps); TilingData NO
//   hasScale/hasBias.
// ===========================================================================
int32_t ComputeBranch4Tiling(const Mvnv2TilingInputs& in, MvnV2TilingData& out)
{
    // ─── Step 1: Four-step axis fuse (§9.4.3 / DESIGN-BRANCH-4.md §0) ───
    //   tail-A: axisNum is odd (ARA/ARARA), pat.isTailR=false.
    FuseResult pat;
    FuseAxisFourSteps(in.shape, in.axes, in.axesCount, pat);

    // ─── Step 2: Three-step UB split (§2.2, Phase 1 reuse normal tail-A) ───
    //   ComputeAUbFactor → ComputeRUbFactor → ExpandAIfRFullyLoaded.
    //   tail-A: atmp = maxInnerA (不降); aUbFactorAlign = CeilAlign when
    //   aSplit==LastA; rUbFactorAlign = rUbFactor; 无 FloorAlign; cacheBuf ≤ 4096.
    UbSplitResult sp;
    ComputeUbSplit(pat, in.dtype, in.coreNum, in.ubSize, in.blockSize, in.cacheLineSize, sp);

    // ─── Step 3: Multicore split (§9.7, Phase 1 A/R loop counts) ───
    MulticoreResult mc;
    ComputeMulticore(pat, sp, in.coreNum, mc);

    // ─── Step 4: ComputeGroupSplit — A×R 2D 分核 (§2.1, group-specific) ───
    const int64_t totalOuter = mc.aLoopCntTotal * mc.rLoopCntTotal;
    int64_t perCoreNum = CeilDiv(totalOuter, in.coreNum);
    if (perCoreNum < 1)
        perCoreNum = 1;
    int64_t numBlocks = CeilDiv(totalOuter, perCoreNum);
    int64_t ceilAligned = CeilAlign(numBlocks, mc.aLoopCntTotal);
    int64_t floorAligned = FloorAlign(numBlocks, mc.aLoopCntTotal);
    if (ceilAligned <= in.coreNum) {
        numBlocks = ceilAligned;
    } else {
        numBlocks = floorAligned;
    }
    if (numBlocks < mc.aLoopCntTotal)
        numBlocks = mc.aLoopCntTotal;
    if (numBlocks > in.coreNum) {
        numBlocks = (numBlocks / mc.aLoopCntTotal) * mc.aLoopCntTotal;
    }
    if (numBlocks < mc.aLoopCntTotal)
        numBlocks = mc.aLoopCntTotal;
    const int64_t rGroupCnt = numBlocks / mc.aLoopCntTotal;
    const int64_t aBigCoreLoopCntGrp = 1;
    const int64_t aSmallCoreLoopCntGrp = 1;
    const int32_t aBigCoreCntGrp = 0;

    // ─── Step 5: UB buffer sizes (§4.3 / §9.10.1, Phase 1 same as branch-1) ───
    const int64_t eb = ElemBytes(in.dtype);
    const int64_t unit = sp.aUbFactorAlign * sp.innerAProdAlign * sp.rUbFactorAlign * sp.innerRProdAlign;
    const int64_t preReduceUbSize = CeilAlign(unit * eb, in.blockSize);
    const int64_t tmpBufUbSize = CeilAlign(unit * static_cast<int64_t>(sizeof(float)), in.blockSize);
    const int64_t postReduceUbSize = CeilAlign(sp.aUbFactorAlign * sp.innerAProdAlign * eb, in.blockSize);

    // ─── Step 6: axisStride (row-major, §9.4.3 post-fuse) ───
    int64_t stride[MAX_PATTERN_RANK];
    for (int i = 0; i < MAX_PATTERN_RANK; ++i)
        stride[i] = 0;
    if (pat.axisNum > 0) {
        stride[pat.axisNum - 1] = 1;
        for (int i = pat.axisNum - 2; i >= 0; --i) {
            stride[i] = stride[i + 1] * pat.axisShape[i + 1];
        }
    }

    // ─── Step 7: invRTotal = 1/∏(R axis sizes) (§9.4.3 post-fuse) ───
    const float invRTotal = ComputeInvRTotal(pat);

    // ─── Fill MvnV2TilingData (§7.1 field set, group path) ───
    //   ⛔ 无 hasScale / hasBias (mvn_v2 无 affine); eps 加在 std 上 (std+eps, fp32 域).
    //   Pattern
    out.axisNum = pat.axisNum;
    for (int i = 0; i < MAX_PATTERN_RANK; ++i) {
        out.axisShape[i] = pat.axisShape[i];
        out.axisStride[i] = stride[i];
    }
    //   Multicore (group overrides: aLoopCntTotal/aSplitChunkCnt unchanged;
    //   big/small core degenerate aPerCore=1; usedCoreNum=numBlocks 2D split)
    out.aLoopCntTotal = mc.aLoopCntTotal;
    out.aSplitChunkCnt = mc.aSplitChunkCnt;
    out.aBigCoreLoopCnt = aBigCoreLoopCntGrp;
    out.aSmallCoreLoopCnt = aSmallCoreLoopCntGrp;
    out.aBigCoreCnt = aBigCoreCntGrp;
    out.usedCoreNum = static_cast<int32_t>(numBlocks);
    //   UB split (Phase 1, tail-A specialized)
    out.aSplitAxisIdx = sp.aSplitAxisIdx;
    out.rSplitAxisIdx = sp.rSplitAxisIdx;
    out.aUbFactor = sp.aUbFactor;
    out.aUbFactorAlign = sp.aUbFactorAlign;
    out.rUbFactor = sp.rUbFactor;
    out.rUbFactorAlign = sp.rUbFactorAlign;
    out.innerAProd = sp.innerAProd;
    out.innerAProdAlign = sp.innerAProdAlign;
    out.innerRProd = sp.innerRProd;
    out.innerRProdAlign = sp.innerRProdAlign;
    //   R loop (Phase 1 total, unchanged — partitioned among rGroups at kernel runtime)
    out.rLoopCntTotal = mc.rLoopCntTotal;
    //   UB sizes (Phase 1, same as branch-1)
    out.preReduceUbSize = preReduceUbSize;
    out.postReduceUbSize = postReduceUbSize;
    out.tmpBufUbSize = tmpBufUbSize;
    out.cacheBufUbSize = CACHE_BUF_UB;
    //   Group (branch-4: rGroupCnt > 0, Phase 2 R 维大小)
    out.rGroupCnt = rGroupCnt;
    //   mvn_v2 extension (eps on std, fp32 domain)
    out.invRTotal = invRTotal;
    out.eps = static_cast<float>(in.eps);

    return 0;
}

} // namespace mvn_v2_host
} // namespace optiling
