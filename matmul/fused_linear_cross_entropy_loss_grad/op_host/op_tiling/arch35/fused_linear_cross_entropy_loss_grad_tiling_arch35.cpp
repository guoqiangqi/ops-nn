/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
 * See the LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp
 * \brief fused_linear_cross_entropy_loss_grad Ascend 950 (arch35) host tiling implementation.
 *
 * Flow: read shapes (op_api has already validated combos) -> mode detection
 * (softmaxOptional empty => memSave) -> TilingKey via ASCENDC_TPL_SEL_PARAM
 * (KEY = mode * 4 + inDtype * 2 + idxDtype) -> platform query (never hardcode)
 * -> per-GEMM MatmulApiTiling with multi-core shrink -> vector/stripe tiling
 * -> workspace sizing -> SetScheduleMode(BATCH_MODE_SCHEDULE) on success.
 */

#include "fused_linear_cross_entropy_loss_grad_tiling_arch35.h"
#include <map>
#include <string>
#include <vector>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "securec.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/matrix/matmul_tiling.h"
#include "matmul/common/op_host/matmul_error_report.h"

using namespace ge;

namespace {

constexpr size_t FLCEG_INPUT_GRAD_IDX = 0;     // grad
constexpr size_t FLCEG_INPUT_IDX = 1;          // input
constexpr size_t FLCEG_WEIGHT_IDX = 2;         // weight
constexpr size_t FLCEG_MASK_IDX = 3;           // target_mask
constexpr size_t FLCEG_TARGET_IDX = 4;        // masked_target
constexpr size_t FLCEG_LOGITS_MAX_IDX = 5;     // logits_max (optional)
constexpr size_t FLCEG_SUM_EXP_IDX = 6;        // sum_expLogits (optional)
constexpr size_t FLCEG_SOFTMAX_IDX = 7;        // softmax (optional, mode switch)

constexpr uint64_t SYS_WORKSPACE_BYTES = 16 * 1024 * 1024;  // MIX/KFC system workspace
constexpr uint32_t ALIGN_16 = 16;
constexpr uint32_t ALIGN_32B = 32;
constexpr uint32_t VEC_BT_TILE = 16;      // Row tile rb (<=32: 2D strided DataCopy blockCount limit)

// Col tile cb cap (perf-tuned): 1024 keeps in 2x64KB + out 2x32KB + aux ~4.4KB ~ 196KB
// <= 248KB per-core UB (shared with AIC Matmul under MIX); smaller V adapt to
// min(alignUp(V,16), 1024).
constexpr uint32_t VEC_V_TILE_MAX = 1024;

// MemSave stripe rows R (16-aligned, >= rb, multiple of rb)
constexpr uint32_t STRIPE_ROWS = 128;

constexpr uint32_t STRIPES_PER_WAVE = 2;   // Logits double-buffer slots (slot = stripe % 2)
constexpr uint64_t IN_DTYPE_BYTES = 2;
constexpr uint64_t FLOAT_BYTES = 4;
// Upper bound for bt/v/h: INT32_MAX covers the int32 fields of TCubeTiling and the
// tail fields; dims beyond it are rejected explicitly (EZ0015) instead of being
// silently truncated during uint32 narrowing.
constexpr uint64_t SHAPE_DIM_MAX = 0x7FFFFFFFULL;  // INT32_MAX
// SetScheduleMode doc: must be 1 (batch co-residency) when the kernel uses
// multi-core sync (SyncAll), otherwise multi-stream deadlock.
constexpr uint32_t SCHED_BATCH_MODE = 1U;

const std::map<ge::DataType, matmul_tiling::DataType> FLCEG_DTYPE_MAP = {
    {ge::DT_FLOAT16, matmul_tiling::DataType::DT_FLOAT16},
    {ge::DT_BF16, matmul_tiling::DataType::DT_BFLOAT16},
    {ge::DT_FLOAT, matmul_tiling::DataType::DT_FLOAT},
};

inline uint32_t CeilDivU32(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

inline uint32_t AlignUpU32(uint32_t a, uint32_t align)
{
    return (a + align - 1) / align * align;
}

inline int64_t AlignUp64(int64_t a, int64_t align)
{
    return (a + align - 1) / align * align;
}

// Formal EZ1008 report for GEMM tiling failure (first and only report point; the
// outer PLOG context must use OP_LOGE_WITHOUT_REPORT to keep the first error unique).
// GetTiling only returns -1 silently, so the reason carries the GEMM tag and m/n/k.
inline void ReportGemmTilingFailed(const char *opName, const char *gemmTag, uint64_t m, uint64_t n, uint64_t k)
{
    static constexpr char fallbackReason[] = "MatmulApiTiling failed (reason formatting unavailable), rc=-1";
    char reasonBuf[256];
    const int sret = snprintf_s(reasonBuf, sizeof(reasonBuf), sizeof(reasonBuf) - 1,
        "%s MatmulApiTiling failed, m=%llu, n=%llu, k=%llu, rc=-1",
        gemmTag, static_cast<unsigned long long>(m), static_cast<unsigned long long>(n),
        static_cast<unsigned long long>(k));
    const char *reason = (sret < 0) ? fallbackReason : reasonBuf;
    Ops::NN::ReportMatmulTilingError(opName, reason);
}

// Multi-core extension: when totalBlock < targetCores, alternately halve singleCoreM/N
// (16-aligned, never below base), then re-run GetTiling with the shrunk tile so that
// M/N/Ka/Kb stay consistent; a failed re-run must go to the failure path (the tiling
// would be a mixed state of shrunk M/N with stale Ka/Kb).
inline bool ShrinkSingleCoreTile(uint32_t m, uint32_t n, uint32_t targetCores,
    matmul_tiling::MatmulApiTiling &mmTiling, AscendC::tiling::TCubeTiling &cubeTiling, uint32_t &outMCnt,
    uint32_t &outNCnt)
{
    uint32_t baseM = static_cast<uint32_t>(cubeTiling.baseM);
    uint32_t baseN = static_cast<uint32_t>(cubeTiling.baseN);
    uint32_t floorM = baseM > ALIGN_16 ? baseM : ALIGN_16;
    uint32_t floorN = baseN > ALIGN_16 ? baseN : ALIGN_16;
    uint32_t shrinkM = true;  // Alternate: M -> N -> M...
    while (true) {
        const uint32_t mCnt = CeilDivU32(m, static_cast<uint32_t>(cubeTiling.singleCoreM));
        const uint32_t nCnt = CeilDivU32(n, static_cast<uint32_t>(cubeTiling.singleCoreN));
        if (mCnt * nCnt >= targetCores) {
            break;
        }
        uint32_t candidate = 0;
        bool canShrink = false;
        if (shrinkM) {
            candidate = AlignUpU32(static_cast<uint32_t>(cubeTiling.singleCoreM) / 2, ALIGN_16);
            canShrink = candidate >= floorM && candidate < static_cast<uint32_t>(cubeTiling.singleCoreM);
        } else {
            candidate = AlignUpU32(static_cast<uint32_t>(cubeTiling.singleCoreN) / 2, ALIGN_16);
            canShrink = candidate >= floorN && candidate < static_cast<uint32_t>(cubeTiling.singleCoreN);
        }
        if (canShrink) {
            if (shrinkM) {
                cubeTiling.singleCoreM = static_cast<int32_t>(candidate);
            } else {
                cubeTiling.singleCoreN = static_cast<int32_t>(candidate);
            }
        } else {
            // Try the other side when this one cannot shrink; exit when neither can
            const bool otherM = !shrinkM;
            uint32_t otherCand = otherM ? AlignUpU32(static_cast<uint32_t>(cubeTiling.singleCoreM) / 2, ALIGN_16)
                                        : AlignUpU32(static_cast<uint32_t>(cubeTiling.singleCoreN) / 2, ALIGN_16);
            bool otherCan = otherM ? (otherCand >= floorM && otherCand < static_cast<uint32_t>(cubeTiling.singleCoreM))
                                     : (otherCand >= floorN && otherCand < static_cast<uint32_t>(cubeTiling.singleCoreN));
            if (!otherCan) {
                break;
            }
            if (otherM) {
                cubeTiling.singleCoreM = static_cast<int32_t>(otherCand);
            } else {
                cubeTiling.singleCoreN = static_cast<int32_t>(otherCand);
            }
        }
        shrinkM = !shrinkM;
    }
    // Re-run tiling with the shrunk tile (M/N/Ka/Kb must stay consistent)
    const int32_t tileM = cubeTiling.singleCoreM;
    const int32_t tileN = cubeTiling.singleCoreN;
    const int32_t orgK = cubeTiling.Ka;
    mmTiling.SetShape(tileM, tileN, orgK);
    if (mmTiling.GetTiling(cubeTiling) == -1) {
        return false;
    }
    outMCnt = CeilDivU32(m, static_cast<uint32_t>(cubeTiling.singleCoreM));
    outNCnt = CeilDivU32(n, static_cast<uint32_t>(cubeTiling.singleCoreN));
    return true;
}

// Reject dims > INT32_MAX before any uint32 narrowing (EZ0015 with a precise
// param name and reason; a bare OP_LOGE would fall back to the internal EZ9999)
inline bool CheckShapeBounds(gert::TilingContext *context, uint64_t bt, uint64_t v, uint64_t h)
{
    if (bt > SHAPE_DIM_MAX) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "input",
            std::to_string(bt).c_str(),
            "dim 0 of input (bt) exceeds supported upper bound 2147483647 (INT32_MAX); "
            "reduce bt to within INT32_MAX");
        return false;
    }
    if (v > SHAPE_DIM_MAX) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "weight",
            std::to_string(v).c_str(),
            "dim 0 of weight (v) exceeds supported upper bound 2147483647 (INT32_MAX); "
            "reduce v to within INT32_MAX");
        return false;
    }
    if (h > SHAPE_DIM_MAX) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "input",
            std::to_string(h).c_str(),
            "dim 1 of input (h) exceeds supported upper bound 2147483647 (INT32_MAX); "
            "reduce h to within INT32_MAX");
        return false;
    }
    return true;
}

// Mode detection (empty softmaxOptional => memSave; required-input combos are already
// rejected by the shared op_api) and dtype read via GetInputDesc; op_api already
// rejected invalid combos, here only map values with a defensive fallback
inline bool ReadDtypeAndMode(gert::TilingContext *context, bool &memSave, ge::DataType &inDtype,
    ge::DataType &idxDtype, ge::DataType &maskDtype)
{
    auto softmaxTensor = context->GetOptionalInputTensor(FLCEG_SOFTMAX_IDX);
    memSave = (softmaxTensor == nullptr);

    const auto *inputDesc = context->GetInputDesc(FLCEG_INPUT_IDX);
    const auto *idxDesc = context->GetInputDesc(FLCEG_TARGET_IDX);
    const auto *maskDesc = context->GetInputDesc(FLCEG_MASK_IDX);
    if (inputDesc == nullptr || idxDesc == nullptr || maskDesc == nullptr) {
        OP_LOGE(context->GetNodeName(),
            "[flceg-arch35] input desc unavailable (input/maskedTarget/targetMask).");
        return false;
    }
    inDtype = inputDesc->GetDataType();
    idxDtype = idxDesc->GetDataType();
    maskDtype = maskDesc->GetDataType();
    if (FLCEG_DTYPE_MAP.find(inDtype) == FLCEG_DTYPE_MAP.end() ||
        (idxDtype != ge::DT_INT64 && idxDtype != ge::DT_INT32) ||
        (maskDtype != ge::DT_UINT8 && maskDtype != ge::DT_BOOL)) {
        OP_LOGE(context->GetNodeName(),
            "[flceg-arch35] unsupported dtype combination (input dtype=%d, masked_target dtype=%d, "
            "target_mask dtype=%d); op_api validation should have rejected it.",
            static_cast<int32_t>(inDtype), static_cast<int32_t>(idxDtype), static_cast<int32_t>(maskDtype));
        return false;
    }
    return true;
}

// Platform query (never hardcode); blockDim is the divisor/rotation stride source
// in the kernel; zero is rejected
inline bool GetBlockDim(gert::TilingContext *context, uint32_t &blockDim, uint32_t &aicNum, uint32_t &aivNum)
{
    if (context->GetPlatformInfo() == nullptr) {
        OP_LOGE(context->GetNodeName(), "[flceg-arch35] platformInfo is nullptr.");
        return false;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    aicNum = ascendcPlatform.GetCoreNumAic();
    aivNum = ascendcPlatform.GetCoreNumAiv();
    if (aicNum == 0 || aivNum == 0) {
        OP_LOGE(context->GetNodeName(),
            "[flceg-arch35] invalid platform core numbers: aicNum=%u, aivNum=%u.", aicNum, aivNum);
        return false;
    }
    blockDim = aicNum < aivNum ? aicNum : aivNum;  // Core group count for MIX_AIC_1_2
    return true;
}

// BT=0/H=0 short-circuit: the kernel handles it directly, no GEMM/vector tiling
inline bool FillShortCircuit(gert::TilingContext *context,
    FusedLinearCrossEntropyLossGradTilingData *tilingData, uint64_t bt, uint64_t v, uint64_t h,
    uint32_t blockDim, size_t *workspaceSizes)
{
    if (bt != 0 && h != 0) {
        return false;
    }
    const int64_t wsUSize = 0;
    tilingData->wsUSize = wsUSize;
    workspaceSizes[0] = SYS_WORKSPACE_BYTES + static_cast<size_t>(wsUSize);
    context->SetBlockDim(blockDim);
    OP_LOGI(context->GetNodeName(), "[flceg-arch35] short-circuit: bt=%lu, v=%lu, h=%lu, blockDim=%u.",
        bt, v, h, blockDim);
    return true;
}

// One GEMM tiling pass: set types/shape, run GetTiling, multi-core shrink, tail fields
inline bool FillGemmTiling(matmul_tiling::MatmulApiTiling &mmTiling, matmul_tiling::DataType mmDtype,
    uint32_t blockDim, bool transA, bool transB, matmul_tiling::DataType cDtype, uint32_t m, uint32_t n,
    uint32_t k, AscendC::tiling::TCubeTiling &cubeTiling, uint32_t &mCnt, uint32_t &nCnt, int32_t &tailM,
    int32_t &tailN)
{
    mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDtype, transA);
    mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDtype, transB);
    mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, cDtype);
    mmTiling.SetBias(false);
    mmTiling.SetBufferSpace(-1, -1, -1, -1);
    mmTiling.SetShape(static_cast<int32_t>(m), static_cast<int32_t>(n), static_cast<int32_t>(k));
    if (mmTiling.GetTiling(cubeTiling) == -1) {
        return false;
    }
    if (!ShrinkSingleCoreTile(m, n, blockDim, mmTiling, cubeTiling, mCnt, nCnt)) {
        return false;
    }
    const uint32_t scM = static_cast<uint32_t>(cubeTiling.singleCoreM);
    const uint32_t scN = static_cast<uint32_t>(cubeTiling.singleCoreN);
    tailM = static_cast<int32_t>(m - (mCnt - 1) * scM);
    tailN = static_cast<int32_t>(n - (nCnt - 1) * scN);
    return true;
}

// dgrad M=BT,N=H,K=V; wgrad M=V,N=H,K=BT (transA)
inline bool FillDualGemmTiling(gert::TilingContext *context,
    FusedLinearCrossEntropyLossGradTilingData *tilingData, matmul_tiling::DataType mmDtype, uint32_t blockDim,
    uint64_t bt, uint64_t v, uint64_t h)
{
    matmul_tiling::MatmulApiTiling mmTiling;
    if (!FillGemmTiling(mmTiling, mmDtype, blockDim, false, false, mmDtype, static_cast<uint32_t>(bt),
        static_cast<uint32_t>(h), static_cast<uint32_t>(v), tilingData->dgradT, tilingData->dgradMIdxCnt,
        tilingData->dgradNIdxCnt, tilingData->dgradTailM, tilingData->dgradTailN)) {
        ReportGemmTilingFailed(context->GetNodeName(), "dgrad", bt, h, v);
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
            "[flceg-arch35] dgrad MatmulApiTiling failed, m(bt)=%llu, n(h)=%llu, k(v)=%llu, rc=-1.",
            static_cast<unsigned long long>(bt), static_cast<unsigned long long>(h),
            static_cast<unsigned long long>(v));
        return false;
    }

    matmul_tiling::MatmulApiTiling mmTilingW;
    if (!FillGemmTiling(mmTilingW, mmDtype, blockDim, true, false, mmDtype, static_cast<uint32_t>(v),
        static_cast<uint32_t>(h), static_cast<uint32_t>(bt), tilingData->wgradT, tilingData->wgradMIdxCnt,
        tilingData->wgradNIdxCnt, tilingData->wgradTailM, tilingData->wgradTailN)) {
        ReportGemmTilingFailed(context->GetNodeName(), "wgrad", v, h, bt);
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
            "[flceg-arch35] wgrad MatmulApiTiling failed, m(v)=%llu, n(h)=%llu, k(bt)=%llu, rc=-1.",
            static_cast<unsigned long long>(v), static_cast<unsigned long long>(h),
            static_cast<unsigned long long>(bt));
        return false;
    }
    tilingData->dgradBlockCnt = tilingData->dgradMIdxCnt * tilingData->dgradNIdxCnt;
    tilingData->wgradBlockCnt = tilingData->wgradMIdxCnt * tilingData->wgradNIdxCnt;
    return true;
}

// Stage-1 fwd/stripe tiling (memSave only; zeroed in high-perf mode).
// fwdT: SetShape(R, V, H), transB=true (weight^T), C=FP32 for logits precision;
// the M/N grid includes N column splits (transB column-slice semantics).
inline bool FillFwdStripeTiling(gert::TilingContext *context,
    FusedLinearCrossEntropyLossGradTilingData *tilingData, bool memSave, uint32_t blockDim, uint64_t bt,
    uint64_t v, uint64_t h)
{
    if (!memSave) {
        tilingData->stripeRows = 0;
        tilingData->stripeCnt = 0;
        tilingData->waveCnt = 0;
        tilingData->fwdMIdxCnt = 0;
        tilingData->fwdNIdxCnt = 0;
        return true;
    }
    matmul_tiling::MatmulApiTiling mmTiling;
    // fwd tail blocks are generalized in-kernel via min(sc, remaining); placeholders here
    int32_t fwdTailMUnused = 0;
    int32_t fwdTailNUnused = 0;
    if (!FillGemmTiling(mmTiling, matmul_tiling::DataType::DT_FLOAT, blockDim, false, true,
        matmul_tiling::DataType::DT_FLOAT, STRIPE_ROWS, static_cast<uint32_t>(v), static_cast<uint32_t>(h),
        tilingData->fwdT, tilingData->fwdMIdxCnt, tilingData->fwdNIdxCnt, fwdTailMUnused, fwdTailNUnused)) {
        ReportGemmTilingFailed(context->GetNodeName(), "fwd", STRIPE_ROWS, v, h);
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
            "[flceg-arch35] fwd MatmulApiTiling failed, m(R)=%u, n(v)=%llu, k(h)=%llu, rc=-1.",
            STRIPE_ROWS, static_cast<unsigned long long>(v), static_cast<unsigned long long>(h));
        return false;
    }
    const uint32_t stripeRows = STRIPE_ROWS;
    tilingData->stripeRows = stripeRows;
    tilingData->stripeCnt = CeilDivU32(static_cast<uint32_t>(bt), stripeRows);
    tilingData->waveCnt = CeilDivU32(tilingData->stripeCnt, STRIPES_PER_WAVE);  // slot = stripe % 2
    return true;
}

// Vector stage tiling: row tile rb, col tile cb (adaptive, 16-aligned)
inline void FillVectorTiling(FusedLinearCrossEntropyLossGradTilingData *tilingData, uint64_t bt, uint64_t v)
{
    const uint32_t rb = VEC_BT_TILE;
    uint32_t cb = AlignUpU32(static_cast<uint32_t>(v) < VEC_V_TILE_MAX ? static_cast<uint32_t>(v) : VEC_V_TILE_MAX,
        ALIGN_16);
    if (cb == 0) {
        cb = ALIGN_16;
    }
    tilingData->vecBtTile = rb;
    tilingData->vecVTile = cb;
    tilingData->vecRowCnt = CeilDivU32(static_cast<uint32_t>(bt), rb);
    tilingData->vecRowTail = static_cast<uint32_t>(bt) - (tilingData->vecRowCnt - 1) * rb;
    tilingData->vecColCnt = CeilDivU32(static_cast<uint32_t>(v), cb);
    tilingData->vecColTail = static_cast<uint32_t>(v) - (tilingData->vecColCnt - 1) * cb;
    tilingData->vecTileCnt = tilingData->vecRowCnt * tilingData->vecColCnt;
}

// Workspace: U (input dtype) + memSave logits double-buffer (STRIPES_PER_WAVE * R * V * FP32)
inline void FillWorkspace(FusedLinearCrossEntropyLossGradTilingData *tilingData, bool memSave, uint64_t bt,
    uint64_t v, size_t *workspaceSizes)
{
    const int64_t wsUSize = AlignUp64(static_cast<int64_t>(bt) * static_cast<int64_t>(v) *
        static_cast<int64_t>(IN_DTYPE_BYTES), ALIGN_32B);
    const int64_t wsLogitsSize = memSave ?
        AlignUp64(static_cast<int64_t>(STRIPES_PER_WAVE) * static_cast<int64_t>(STRIPE_ROWS) *
            static_cast<int64_t>(v) * static_cast<int64_t>(FLOAT_BYTES), ALIGN_32B) : 0;
    tilingData->wsUSize = wsUSize;

    workspaceSizes[0] = SYS_WORKSPACE_BYTES + static_cast<size_t>(wsUSize) + static_cast<size_t>(wsLogitsSize);
}

// Required on success: the kernel uses SyncAll, so batch co-residency must be
// enabled to avoid multi-stream deadlock
inline ge::graphStatus SetBatchScheduleMode(gert::TilingContext *context)
{
    const ge::graphStatus schedRet = context->SetScheduleMode(SCHED_BATCH_MODE);
    if (schedRet != ge::GRAPH_SUCCESS) {
        Ops::NN::ReportMatmulTilingError(context->GetNodeName(),
            "SetScheduleMode(BATCH_MODE_SCHEDULE=" + std::to_string(SCHED_BATCH_MODE) + ") failed, ret=" +
            std::to_string(static_cast<int32_t>(schedRet)) + ".");
    }
    return schedRet;
}

inline void LogMainline(gert::TilingContext *context, const FusedLinearCrossEntropyLossGradTilingData *tilingData,
    bool memSave, uint64_t bt, uint64_t v, uint64_t h, uint32_t blockDim, uint32_t aicNum, uint32_t aivNum)
{
    if (memSave) {
        OP_LOGI(context->GetNodeName(),
            "[flceg-arch35] memSave mainline: bt=%lu, v=%lu, h=%lu, blockDim=%u(aic=%u, aiv=%u), "
            "fwdGrid=%ux%u(scM=%d, scN=%d), dgradGrid=%ux%u(scM=%d, scN=%d), wgradGrid=%ux%u(scM=%d, scN=%d), "
            "stripe R=%u cnt=%u tail=%u waves=%u, vec rb=%u cb=%u, wsU=%ldB, wsLogits=%ldB.",
            bt, v, h, blockDim, aicNum, aivNum, tilingData->fwdMIdxCnt, tilingData->fwdNIdxCnt,
            tilingData->fwdT.singleCoreM, tilingData->fwdT.singleCoreN, tilingData->dgradMIdxCnt,
            tilingData->dgradNIdxCnt, tilingData->dgradT.singleCoreM, tilingData->dgradT.singleCoreN,
            tilingData->wgradMIdxCnt, tilingData->wgradNIdxCnt, tilingData->wgradT.singleCoreM,
            tilingData->wgradT.singleCoreN, tilingData->stripeRows, tilingData->stripeCnt,
            tilingData->waveCnt, tilingData->vecBtTile, tilingData->vecVTile,
            static_cast<long>(tilingData->wsUSize),
            static_cast<long>(AlignUp64(static_cast<int64_t>(STRIPES_PER_WAVE) * static_cast<int64_t>(STRIPE_ROWS) *
                static_cast<int64_t>(v) * static_cast<int64_t>(FLOAT_BYTES), ALIGN_32B)));
    } else {
        OP_LOGI(context->GetNodeName(),
            "[flceg-arch35] highPerf mainline: bt=%lu, v=%lu, h=%lu, blockDim=%u(aic=%u, aiv=%u), "
            "dgradGrid=%ux%u(scM=%d, scN=%d), wgradGrid=%ux%u(scM=%d, scN=%d), vec rb=%u cb=%u tiles=%u, wsU=%ldB.",
            bt, v, h, blockDim, aicNum, aivNum, tilingData->dgradMIdxCnt, tilingData->dgradNIdxCnt,
            tilingData->dgradT.singleCoreM, tilingData->dgradT.singleCoreN, tilingData->wgradMIdxCnt,
            tilingData->wgradNIdxCnt, tilingData->wgradT.singleCoreM, tilingData->wgradT.singleCoreN,
            tilingData->vecBtTile, tilingData->vecVTile, tilingData->vecTileCnt,
            static_cast<long>(tilingData->wsUSize));
    }
}

}  // namespace

namespace optiling {

ge::graphStatus FusedLinearCrossEntropyLossGradTilingArch35(gert::TilingContext *context)
{
    auto inputShape = context->GetInputShape(FLCEG_INPUT_IDX)->GetOriginShape();
    auto weightShape = context->GetInputShape(FLCEG_WEIGHT_IDX)->GetOriginShape();
    const uint64_t bt = static_cast<uint64_t>(inputShape.GetDim(0));
    const uint64_t h = static_cast<uint64_t>(inputShape.GetDim(1));
    const uint64_t v = static_cast<uint64_t>(weightShape.GetDim(0));
    if (!CheckShapeBounds(context, bt, v, h)) {
        return ge::GRAPH_FAILED;
    }

    bool memSave = false;
    ge::DataType inDtype = ge::DT_FLOAT16;
    ge::DataType idxDtype = ge::DT_INT64;
    ge::DataType maskDtype = ge::DT_UINT8;
    if (!ReadDtypeAndMode(context, memSave, inDtype, idxDtype, maskDtype)) {
        return ge::GRAPH_FAILED;
    }

    uint32_t blockDim = 0;
    uint32_t aicNum = 0;
    uint32_t aivNum = 0;
    if (!GetBlockDim(context, blockDim, aicNum, aivNum)) {
        return ge::GRAPH_FAILED;
    }

    // TilingKey = mode * 4 + inDtype * 2 + idxDtype (declaration order: T_IDX, T_IN, MODE)
    const uint64_t idxTplV = (idxDtype == ge::DT_INT32) ? FLCEG_T_IDX_INT32 : FLCEG_T_IDX_INT64;
    const uint64_t inTplV = (inDtype == ge::DT_BF16) ? FLCEG_T_IN_BF16 : FLCEG_T_IN_FP16;
    const uint64_t modeTplV = memSave ? FLCEG_MODE_MEM_SAVE : FLCEG_MODE_HIGH_PERF;
    ASCENDC_TPL_SEL_PARAM(context, idxTplV, inTplV, modeTplV);

    FusedLinearCrossEntropyLossGradTilingData *tilingData =
        context->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    if (tilingData == nullptr) {
        OP_LOGE(context->GetNodeName(), "[flceg-arch35] GetTilingData returns nullptr.");
        return ge::GRAPH_FAILED;
    }
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        OP_LOGE(context->GetNodeName(), "[flceg-arch35] GetWorkspaceSizes returns nullptr.");
        return ge::GRAPH_FAILED;
    }
    *tilingData = FusedLinearCrossEntropyLossGradTilingData{};  // Zero-init: no stale data in unused fields
    tilingData->bt = static_cast<int64_t>(bt);
    tilingData->v = static_cast<int64_t>(v);
    tilingData->h = static_cast<int64_t>(h);
    // uint8 -> LSB-first bitmap, bool -> per-element (runtime field, not encoded in TilingKey)
    tilingData->maskIsBitmap = (maskDtype == ge::DT_UINT8) ? 1U : 0U;
    tilingData->blockDim = blockDim;

    if (FillShortCircuit(context, tilingData, bt, v, h, blockDim, workspaceSizes)) {
        return ge::GRAPH_SUCCESS;
    }

    const matmul_tiling::DataType mmDtype = FLCEG_DTYPE_MAP.at(inDtype);
    if (!FillDualGemmTiling(context, tilingData, mmDtype, blockDim, bt, v, h)) {
        return ge::GRAPH_FAILED;
    }
    if (!FillFwdStripeTiling(context, tilingData, memSave, blockDim, bt, v, h)) {
        return ge::GRAPH_FAILED;
    }
    FillVectorTiling(tilingData, bt, v);
    FillWorkspace(tilingData, memSave, bt, v, workspaceSizes);

    context->SetBlockDim(blockDim);
    const ge::graphStatus schedRet = SetBatchScheduleMode(context);
    if (schedRet != ge::GRAPH_SUCCESS) {
        return schedRet;
    }
    LogMainline(context, tilingData, memSave, bt, v, h, blockDim, aicNum, aivNum);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling
