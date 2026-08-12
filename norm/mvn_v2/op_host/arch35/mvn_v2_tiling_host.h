// =============================================================================
// mvn_v2_package/op_host/arch35/mvn_v2_tiling_host.h
// =============================================================================
//
// ROLE: Pure-function interface for MvnV2 public Host Tiling logic
//   (DESIGN §9.3–§9.8). Decoupled from the CANN TilingContext glue so that
//   TilingUT (tests/tiling/test_tiling.cpp) can compile against the SAME source
//   as the real TilingFunc (mvn_v2_tiling_arch35.cpp) — same-source UT.
//
//   This header declares the testable pure-computation units of the public
//   (non-branch) tiling pipeline. Each function maps to a DESIGN §9.x formula:
//     §9.3   ValidatePlatformParams   — 5 hardware params non-0
//     §9.4.1 ValidateInputs           — dtype→format→rank→axes→shape
//     §9.4.2 ClassifyEmptyTensor       — EMPTY_A / EMPTY_R / non-empty
//     §9.4.3 FuseAxisFourSteps         — drop1→fuse→padLeadingA→padR
//     §9.6   ComputeUbSplit            — 3-step A/R UB factor
//     §9.7   ComputeMulticore          — fused A loop split + R loop cnt
//     §9.8   ShouldUseGroup            — group trigger bool
//
//   Task 25 (this file + stub .cpp + UT) delivers the TDD RED baseline:
//   stub implementations do NOT fill outputs (sentinel), so UT pass count = 0.
//   Task 26 replaces stubs with real §9 formulas → UT all green.
//
// CONTRACT SOURCE: docs/mvn_v2/DESIGN.md §9.3–§9.8, §9.10.1.
// KEY CONSTRAINTS (mvn_v2): input x only (no scale/bias); dtype fp16/fp32 only;
//   eps default 1e-9 added on std; format NCHW 4-D; rank(x)==4.
// =============================================================================

#ifndef OPS_NORM_MVN_V2_TILING_HOST_H_
#define OPS_NORM_MVN_V2_TILING_HOST_H_

#include <cstdint>
#include "graph/types.h"                               // ge::DataType
#include "../../op_kernel/arch35/mvn_v2_tiling_data.h" // MAX_PATTERN_RANK, MvnV2TilingData

namespace optiling {
namespace mvn_v2_host {

// ---------------------------------------------------------------------------
// Sentinel for stub implementations (TDD RED baseline = 0 pass).
// Real impl (Task 26) never produces this value; oracle never expects it.
// ---------------------------------------------------------------------------
constexpr int32_t STUB_SENTINEL = INT32_MIN;

// ---------------------------------------------------------------------------
// Mvnv2TilingInputs — raw inputs to the public tiling pipeline (§9.1/§9.3).
//   shape[4]      : NCHW 4-D shape (rank==4, §2.4)
//   axes[...]     : reduction axes attr values, each ∈ [0,4) (§2.4)
//   axesCount     : number of valid axes entries (0 = empty axes, valid)
//   dtype         : DT_FLOAT16 or DT_FLOAT (§2.2, fp16/fp32 only)
//   coreNum       : available AIV cores (§9.3, GetCoreNumAiv)
//   ubSize        : UB bytes per core (§9.3, GetCoreMemSize(UB))
//   blockSize     : UB搬运对齐粒度 bytes (§9.3, Ascend950=32)
//   cacheLineSize : cache line bytes (§9.3, Ascend950=512)
//   vectorSize    : vector寄存器位宽 (§9.3)
//   eps           : eps attr (default 1e-9, added on std, §1.3)
// ---------------------------------------------------------------------------
struct Mvnv2TilingInputs {
    int64_t shape[4];
    const int64_t* axes;
    int32_t axesCount;
    ge::DataType dtype;
    int32_t coreNum;
    int64_t ubSize;
    int64_t blockSize;
    int64_t cacheLineSize;
    int64_t vectorSize;
    double eps;
};

// ---------------------------------------------------------------------------
// FuseResult — output of §9.4.3 four-step axis fuse.
//   axisNum       : fused pattern axis count (2~MAX_PATTERN_RANK)
//   axisShape[i]  : fused axis size (elements), unused slots = 1
//   axisType[i]   : 0=A (non-reduce), 1=R (reduce); i even→A, i odd→R
//   isTailR       : 1 = tail-R (even axisNum, pattern AR/ARAR)
//                   0 = tail-A (odd axisNum, pattern ARA/ARARA)
// ---------------------------------------------------------------------------
struct FuseResult {
    int32_t axisNum;
    int64_t axisShape[MAX_PATTERN_RANK];
    int64_t axisType[MAX_PATTERN_RANK];
    int32_t isTailR;
};

// ---------------------------------------------------------------------------
// UbSplitResult — output of §9.6 three-step UB split.
//   aSplitAxisIdx / rSplitAxisIdx : UB内被切分的 A/R 轴下标
//   aUbFactor / aUbFactorAlign    : valid / padded A 维元素数
//   rUbFactor / rUbFactorAlign    : valid / padded R 维元素数
//   innerAProd / innerAProdAlign  : actual / padded ∏(inner A axes)
//   innerRProd / innerRProdAlign  : actual / padded ∏(inner R axes)
// ---------------------------------------------------------------------------
struct UbSplitResult {
    int32_t aSplitAxisIdx;
    int32_t rSplitAxisIdx;
    int64_t aUbFactor;
    int64_t aUbFactorAlign;
    int64_t rUbFactor;
    int64_t rUbFactorAlign;
    int64_t innerAProd;
    int64_t innerAProdAlign;
    int64_t innerRProd;
    int64_t innerRProdAlign;
};

// ---------------------------------------------------------------------------
// MulticoreResult — output of §9.7 multicore split.
//   aLoopCntTotal     : ∏(outer A) × aSplitChunkCnt
//   aSplitChunkCnt    : CeilDiv(axisShape[aSplit], aUbFactor)
//   aBigCoreLoopCnt   : 前 aBigCoreCnt 核 aLoop 数 (= small + 1)
//   aSmallCoreLoopCnt : 其余核 aLoop 数 (= total / coreNum, floor)
//   aBigCoreCnt       : 大核个数 (= total % coreNum)
//   usedCoreNum       : 实际使用核数
//   rLoopCntTotal     : ∏(outer R) × CeilDiv(axisShape[rSplit], rUbFactor)
// ---------------------------------------------------------------------------
struct MulticoreResult {
    int64_t aLoopCntTotal;
    int64_t aSplitChunkCnt;
    int64_t aBigCoreLoopCnt;
    int64_t aSmallCoreLoopCnt;
    int32_t aBigCoreCnt;
    int32_t usedCoreNum;
    int64_t rLoopCntTotal;
};

// ===========================================================================
// Pure-function declarations (§9.3–§9.8)
// ===========================================================================

// §9.3 — Validate 5 hardware params non-0. Returns 0=ok, negative=error.
int32_t ValidatePlatformParams(int32_t coreNum, int64_t ubSize, int64_t blockSize, int64_t cacheLineSize,
                               int64_t vectorSize);

// §9.4.1 — Validate inputs (dtype→format→rank→axes→shape, order fixed).
//   dtype : must be fp16 or fp32 (§2.2)
//   rank  : must == 4 (§2.4)
//   axes  : each ∈ [0, rank) (§2.4)
//   Returns 0=pass, negative=error code.
int32_t ValidateInputs(ge::DataType dtype, int32_t rank, const int64_t* axes, int32_t axesCount);

// §9.4.2 — Classify empty tensor (before four-step fuse).
//   Returns: 0=non-empty, 1=EMPTY_A (A axis==0), 2=EMPTY_R (R axis==0, all A>0).
int32_t ClassifyEmptyTensor(const int64_t shape[4], const int64_t* axes, int32_t axesCount);

// §9.4.3 — Four-step axis fuse (order: drop1→fuse→padLeadingA→padR).
//   Fills out.axisNum / axisShape[] / axisType[] / isTailR.
void FuseAxisFourSteps(const int64_t shape[4], const int64_t* axes, int32_t axesCount, FuseResult& out);

// §9.6 — Three-step UB split (ComputeAUbFactor→ComputeRUbFactor→ExpandAIfRFullyLoaded).
//   Fills out with aUbFactor etc. Needs fused pattern + platform params.
void ComputeUbSplit(const FuseResult& pat, ge::DataType dtype, int32_t coreNum, int64_t ubSize, int64_t blockSize,
                    int64_t cacheLineSize, UbSplitResult& out);

// §9.7 — Multicore split (ComputeFusedALoopSplit + ComputeRLoopCnt).
//   Fills out with aLoopCntTotal / usedCoreNum / rLoopCntTotal etc.
void ComputeMulticore(const FuseResult& pat, const UbSplitResult& split, int32_t coreNum, MulticoreResult& out);

// §9.8 — Group trigger: A not full-core && R has parallelism.
//   Returns 0=false, 1=true.
int32_t ShouldUseGroup(int64_t aOuter, int64_t rOuter, int32_t coreNum);

// mvn_v2 extension — invRTotal = 1.0f / ∏(R axis sizes). 0.0f if no R axis.
float ComputeInvRTotal(const FuseResult& pat);

// ===========================================================================
// Branch-0 (normal-tail-R) — full branch tiling pipeline (DESIGN-BRANCH-0.md §2).
//   Entry conditions (verified by caller): non-empty tensor, fused pattern is
//   tail-R (even axisNum, AR/ARAR), ShouldUseGroup returns false.
//   Orchestrates: FuseAxisFourSteps → ComputeUbSplit(tail-R) → ComputeMulticore
//   → ComputeUbSizes → fill MvnV2TilingData (rGroupCnt=0, normal path).
//   Returns 0=ok, negative=error.
//   Task 27 (UT): stub impl → 0 PASSED. Task 28: real impl → all PASSED.
// ===========================================================================
int32_t ComputeBranch0Tiling(const Mvnv2TilingInputs& in, MvnV2TilingData& out);

// ===========================================================================
// Branch-1 (normal-tail-A) — full branch tiling pipeline (DESIGN-BRANCH-1.md §2).
//   Entry conditions (verified by caller): non-empty tensor, fused pattern is
//   tail-A (odd axisNum, ARA/ARARA), ShouldUseGroup returns false.
//   Orchestrates: FuseAxisFourSteps → ComputeUbSplit(tail-A) → ComputeMulticore
//   → ComputeUbSizes → fill MvnV2TilingData (rGroupCnt=0, normal path).
//   tail-A specialization (§2.2): atmp=maxInnerA (不降);
//     aUbFactorAlign=CeilAlign(.,bsElem) when aSplit==LastA (burst tail);
//     rUbFactorAlign=rUbFactor (R 非 burst tail, 不 CeilAlign); 无 FloorAlign 守卫.
//   Returns 0=ok, negative=error.
//   Task 34 (UT): stub impl → 0 PASSED. Task 35: real impl → all PASSED.
// ===========================================================================
int32_t ComputeBranch1Tiling(const Mvnv2TilingInputs& in, MvnV2TilingData& out);

// ===========================================================================
// Branch-2 (empty) — empty tensor short-circuit tiling (DESIGN-BRANCH-2.md §2).
//   Entry condition (verified by caller): any dim == 0 (short-circuits BEFORE
//   the four-step fuse, DESIGN §9.4.2). Internally dispatches by A/R axis
//   classification (ClassifyEmptyTensor):
//     EMPTY_A (∃ A axis == 0) → usedCoreNum=0, axisNum=0, eps passthrough,
//        invRTotal=0; all other fields 0 (kernel全核早退,零计算零IO).
//     EMPTY_R (∃ R axis == 0 && ∀ A > 0) → aTotal=∏(A axes), aUbFactor via
//        single-buf 64KB cap + four constraints (§2.2), big/small core balance
//        (§2.2), postReduceUbSize=CeilAlign(aUbFactor×sizeof(D_T),blockSize),
//        tmpBufUbSize=0 (N_tmp=0, NaN direct D_T), axisShape[0]=aTotal,
//        usedCoreNum=balance result; invRTotal=0 (not consumed, R_total=0).
//   §7.4 field remapping: EMPTY_A/EMPTY_R share key=2, kernel distinguishes
//   by usedCoreNum (0 → early-exit; >0 → Duplicate(NaN)).
//   Returns 0=ok, negative=error.
//   Task 41 (UT): stub impl → 0 PASSED. Task 42: real impl → all PASSED.
//   KEY CONSTRAINTS (mvn_v2): input x only (no scale/bias); dtype fp16/fp32
//   only; eps added on std (empty不读,保持字段一致); TilingData has NO
//   hasScale/hasBias; rGroupCnt=0 (empty no group).
// ===========================================================================
int32_t ComputeBranch2Tiling(const Mvnv2TilingInputs& in, MvnV2TilingData& out);

// ===========================================================================
// Branch-3 (group-tail-R) — group 2D split tiling (DESIGN-BRANCH-3.md §2).
//   Entry conditions (verified by caller): non-empty tensor, fused pattern is
//   tail-R (even axisNum, AR/ARAR), ShouldUseGroup(aLoopCntTotal, rLoopCntTotal,
//   coreNum) returns true (aLoopCntTotal ≤ coreNum/2 && rLoopCntTotal ≥ 2).
//
//   Orchestrates: FuseAxisFourSteps → ComputeUbSplit(tail-R, Phase 1 reuse
//   normal) → ComputeMulticore → ComputeGroupSplit (A×R 2D 分核) → ComputeUbSizes
//   → fill MvnV2TilingData (rGroupCnt > 0, group path).
//
//   §2.1 ComputeGroupSplit:
//     totalOuter = aLoopCntTotal × rLoopCntTotal
//     perCoreNum = CeilDiv(totalOuter, coreNum)
//     numBlocks  = CeilDiv(totalOuter, perCoreNum)
//     numBlocks  = (CeilAlign(numBlocks, aLoopCntTotal) ≤ coreNum)
//                  ? CeilAlign(numBlocks, aLoopCntTotal)
//                  : FloorAlign(numBlocks, aLoopCntTotal)
//     usedCoreNum = numBlocks            (→ SetBlockDim)
//     rGroupCnt   = numBlocks / aLoopCntTotal  (Phase 2 R 维大小, > 0)
//     aPerCore = 1 恒成立 (numBlocks 对齐到 aLoopCntTotal → 每核 1 个 aGroup)
//     → aBigCoreLoopCnt=1, aSmallCoreLoopCnt=1, aBigCoreCnt=0
//
//   §2.2 Phase 1 UB切分: reuse normal ComputeUbSplit (tail-R, isTailR=true).
//   §2.3 Phase 2 aUbFactorPhase2: derived in-kernel from (rGroupCnt, aTotal,
//       preReduceUbSize) — NOT a TilingData field.
//
//   Workspace (set by glue): ws[0] = sysWs + rGroupCnt × aTotal × sizeof(float).
//   SetScheduleMode(1) (SyncAll cross-core sync, set by glue).
//
//   Returns 0=ok, negative=error.
//   Task 48 (UT): stub impl → 0 PASSED. Task 49: real impl → all PASSED.
//   KEY CONSTRAINTS (mvn_v2): input x only (no scale/bias/affine); dtype fp16/fp32
//   only; eps added on std (std+eps, not var+eps); TilingData NO hasScale/hasBias.
// ===========================================================================
int32_t ComputeBranch3Tiling(const Mvnv2TilingInputs& in, MvnV2TilingData& out);

// ===========================================================================
// Branch-4 (group-tail-A) — group 2D split tiling (DESIGN-BRANCH-4.md §2).
//   Entry conditions (verified by caller): non-empty tensor, fused pattern is
//   tail-A (odd axisNum, ARA/ARARA), ShouldUseGroup(aLoopCntTotal, rLoopCntTotal,
//   coreNum) returns true (aLoopCntTotal ≤ coreNum/2 && rLoopCntTotal ≥ 2).
//
//   Structure identical to branch-3 (group-tail-R): orchestrates FuseAxisFourSteps
//   → ComputeUbSplit(tail-A, Phase 1 reuse normal) → ComputeMulticore →
//   ComputeGroupSplit (A×R 2D 分核) → ubSizes → strides → invRTotal → fill
//   MvnV2TilingData (rGroupCnt > 0, group path). The only difference from
//   branch-3 is isTailR=false (tail-A), which is handled inside ComputeUbSplit
//   via pat.isTailR (atmp=maxInnerA 不降, aUbFactorAlign=CeilAlign when
//   aSplit==LastA, rUbFactorAlign=rUbFactor, 无 FloorAlign 守卫).
//
//   Phase 2 aUbFactorPhase2: derived in-kernel (NOT a TilingData field).
//   Workspace (set by glue): ws[0] = sysWs + rGroupCnt × aTotal × sizeof(float).
//   SetScheduleMode(1) (SyncAll cross-core sync, set by glue).
//
//   Returns 0=ok, negative=error.
//   Task 55 (UT): stub impl → 0 PASSED. Task 56: real impl → all PASSED.
//   KEY CONSTRAINTS (mvn_v2): input x only (no scale/bias/affine); dtype fp16/fp32
//   only; eps added on std (std+eps, not var+eps); TilingData NO hasScale/hasBias.
// ===========================================================================
int32_t ComputeBranch4Tiling(const Mvnv2TilingInputs& in, MvnV2TilingData& out);

} // namespace mvn_v2_host
} // namespace optiling

#endif // OPS_NORM_MVN_V2_TILING_HOST_H_
