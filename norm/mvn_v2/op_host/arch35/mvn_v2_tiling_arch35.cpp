// =============================================================================
// mvn_v2_package/op_host/arch35/mvn_v2_tiling_arch35.cpp
// =============================================================================
//
// ROLE: Host-side tiling glue for MvnV2 on arch35 (Ascend 950).
//   Wires the CANN TilingContext to the pure-function branch-0 tiling pipeline
//   (mvn_v2_tiling_host.cpp :: ComputeBranch0Tiling, DESIGN-BRANCH-0.md §2).
//
//   TilingFuncMvnV2:
//     1. Read platform (coreNum, ubSize), x shape (4-D NCHW), dtype, eps/axes attrs.
//     2. Build Mvnv2TilingInputs and call ComputeBranch0Tiling → fills
//        MvnV2TilingData (fused pattern, UB split, multicore, invRTotal, eps).
//     3. Override usedCoreNum = min(coreNum, realGroups) so the per-group kernel
//        (mvn_v2_kernel.h) gets full core parallelism across reduction groups.
//     4. Set tiling key (RANK_4 for 4-D), blockDim = usedCoreNum, workspace =
//        system workspace size (normal branch has no user workspace).
//
// CONTRACT SOURCE: docs/mvn_v2/develop/proto.md, DESIGN-BRANCH-0.md §2/§8.
// KEY CONSTRAINTS (mvn_v2): input x only (no scale/bias); dtype fp16/fp32 only;
//   eps default 1e-9 added on std; format NCHW 4-D; rank(x)==4.
// =============================================================================

#include "register/op_def_registry.h"                  // IMPL_OP_OPTILING
#include "log/log.h"                                   // OP_LOGE, OP_LOGI, OP_CHECK_NULL_WITH_CONTEXT
#include "op_common/op_host/util/platform_util.h"      // PlatformAscendC
#include "tiling/platform/platform_ascendc.h"          // PlatformAscendC
#include "graph/types.h"                               // ge::DataType
#include "exe_graph/runtime/extended_kernel_context.h" // gert::TilingContext
#include "exe_graph/runtime/runtime_attrs.h"           // gert::RuntimeAttrs
#include "exe_graph/runtime/continuous_vector.h"       // TypedContinuousVector
#include "../../op_kernel/arch35/mvn_v2_tiling_data.h" // MvnV2TilingData
#include "../../op_kernel/arch35/mvn_v2_struct.h"      // MVN_V2_RANK_4, GET_TPL_TILING_KEY
#include "mvn_v2_tiling_arch35.h"                      // MvnV2CompileInfo
#include "mvn_v2_tiling_host.h"                        // ComputeBranch0Tiling, Mvnv2TilingInputs
namespace optiling {

// ---------------------------------------------------------------------------
// Read x 4-D shape into shape[4].
// ---------------------------------------------------------------------------
static ge::graphStatus ReadXShape(gert::TilingContext* ctx, int64_t shape[4])
{
    auto* xShape = ctx->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, xShape);
    gert::Shape s = xShape->GetStorageShape();
    if (s.GetDimNum() != 4) {
        OP_LOGE(ctx->GetNodeName(), "mvn_v2 expects 4-D NCHW input, got rank %zu", s.GetDimNum());
        return ge::GRAPH_FAILED;
    }
    for (size_t d = 0; d < 4; ++d)
        shape[d] = s.GetDim(d);
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// TilingFuncMvnV2 — runtime tiling entry point (registered via IMPL_OP_OPTILING).
// ---------------------------------------------------------------------------
static ge::graphStatus TilingFuncMvnV2(gert::TilingContext* context)
{
    // --- Platform ---
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ap = platform_ascendc::PlatformAscendC(platformInfo);
    int32_t coreNum = static_cast<int32_t>(ap.GetCoreNumAiv());
    uint64_t ubSize = 0;
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    // --- x shape / dtype ---
    int64_t shape[4] = {0, 0, 0, 0};
    if (ReadXShape(context, shape) != ge::GRAPH_SUCCESS)
        return ge::GRAPH_FAILED;
    auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();

    // --- attrs: eps (attr[0], Float), axes (attr[1], ListInt) ---
    double eps = 1.0e-9;
    std::vector<int64_t> axesVec;
    const auto* attrs = context->GetAttrs();
    bool axesAttrPresent = false;
    if (attrs != nullptr) {
        const float* epsPtr = attrs->GetAttrPointer<float>(0);
        if (epsPtr != nullptr)
            eps = static_cast<double>(*epsPtr);
        const auto* axesArr = attrs->GetListInt(1);
        if (axesArr != nullptr) {
            axesAttrPresent = true; // attr explicitly provided (even if empty list)
            const int64_t* data = axesArr->GetData();
            size_t cnt = axesArr->GetSize();
            for (size_t i = 0; i < cnt; ++i)
                axesVec.push_back(data[i]);
        }
    }
    // Only use default [0,2,3] when axes attr is absent entirely.
    // When axes=[] is explicitly provided (axesAttrPresent && axesVec.empty()),
    // keep it empty — FuseAxisFourSteps PadRIfPureA handles it (R=1, tail-A, y=0).
    if (axesVec.empty() && !axesAttrPresent) {
        axesVec = {0, 2, 3};
    } // default axes per proto.md

    // Empty tensor short-circuit (any dim == 0): dispatch to branch-2 empty
    // tiling (DESIGN §9.4.2 / DESIGN-BRANCH-2.md §2). Short-circuits BEFORE
    // the four-step fuse. ComputeBranch2Tiling internally classifies EMPTY_A
    // (A-axis=0, usedCoreNum=0) vs EMPTY_R (R-axis=0, ∀A>0, NaN fixate path)
    // and fills MvnV2TilingData per §7.4 field remapping.
    int64_t totalElems = shape[0] * shape[1] * shape[2] * shape[3];
    if (totalElems == 0) {
        auto* td = context->GetTilingData<MvnV2TilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, td);
        mvn_v2_host::Mvnv2TilingInputs emptyIn{};
        for (int i = 0; i < 4; ++i)
            emptyIn.shape[i] = shape[i];
        emptyIn.axes = axesVec.data();
        emptyIn.axesCount = static_cast<int32_t>(axesVec.size());
        emptyIn.dtype = dtype;
        emptyIn.coreNum = coreNum;
        emptyIn.ubSize = static_cast<int64_t>(ubSize);
        emptyIn.blockSize = 32;
        emptyIn.cacheLineSize = 512;
        emptyIn.vectorSize = 256;
        emptyIn.eps = eps;
        if (mvn_v2_host::ComputeBranch2Tiling(emptyIn, *td) != 0) {
            OP_LOGE(context->GetNodeName(), "ComputeBranch2Tiling failed (empty tensor)");
            return ge::GRAPH_FAILED;
        }
        // EMPTY_A: usedCoreNum=0 → SetBlockDim(1) (framework requires ≥1).
        // EMPTY_R: usedCoreNum>0 → SetBlockDim(usedCoreNum).
        uint32_t blockDim = (td->usedCoreNum > 0) ? static_cast<uint32_t>(td->usedCoreNum) : 1;
        context->SetTilingKey(GET_TPL_TILING_KEY(MVN_V2_RANK_4));
        context->SetBlockDim(blockDim);
        size_t* ws = context->GetWorkspaceSizes(1);
        ws[0] = static_cast<size_t>(ap.GetLibApiWorkSpaceSize());
        OP_LOGI(context->GetNodeName(),
                "Mvnv2Tiling(empty): shape=[%ld,%ld,%ld,%ld] usedCoreNum=%d "
                "aTotal=%ld aUbFactor=%ld blockDim=%u",
                shape[0], shape[1], shape[2], shape[3], td->usedCoreNum, td->axisShape[0], td->aUbFactor, blockDim);
        return ge::GRAPH_SUCCESS;
    }

    // --- Build Mvnv2TilingInputs and run branch tiling ---
    //   Dispatch: empty → branch-2 (handled above); non-empty + tail-R + group
    //   → branch-3 (group-tail-R, A×R 2D 分核); non-empty + tail-R + no group
    //   → branch-0 (normal-tail-R); non-empty + tail-A → branch-1 (normal-tail-A).
    //   Group trigger (DESIGN §9.8 ShouldUseGroup): aLoopCntTotal ≤ coreNum/2
    //   && rLoopCntTotal ≥ 2. Requires fuse + ubsplit + multicore to derive
    //   aLoopCntTotal / rLoopCntTotal (lightweight pre-computation; branch
    //   functions re-derive internally — same-source self-contained pattern).
    mvn_v2_host::Mvnv2TilingInputs in{};
    for (int i = 0; i < 4; ++i)
        in.shape[i] = shape[i];
    in.axes = axesVec.data();
    in.axesCount = static_cast<int32_t>(axesVec.size());
    in.dtype = dtype;
    in.coreNum = coreNum;
    in.ubSize = static_cast<int64_t>(ubSize);
    in.blockSize = 32;
    in.cacheLineSize = 512;
    in.vectorSize = 256;
    in.eps = eps;

    auto* td = context->GetTilingData<MvnV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, td);

    // Determine tail-R vs tail-A via FuseAxisFourSteps (DESIGN §9.4.3).
    mvn_v2_host::FuseResult fuse;
    mvn_v2_host::FuseAxisFourSteps(shape, axesVec.data(), static_cast<int32_t>(axesVec.size()), fuse);

    // Group trigger pre-check: needs aLoopCntTotal / rLoopCntTotal from
    // ComputeUbSplit + ComputeMulticore (DESIGN §9.6 / §9.7).
    mvn_v2_host::UbSplitResult sp;
    mvn_v2_host::ComputeUbSplit(fuse, dtype, coreNum, static_cast<int64_t>(ubSize), 32, 512, sp);
    mvn_v2_host::MulticoreResult mc;
    mvn_v2_host::ComputeMulticore(fuse, sp, coreNum, mc);
    bool useGroup = (mvn_v2_host::ShouldUseGroup(mc.aLoopCntTotal, mc.rLoopCntTotal, coreNum) == 1);

    int32_t tilingRet;
    if (useGroup && fuse.isTailR) {
        // Branch-3 (group-tail-R, A×R 2D 分核, DESIGN-BRANCH-3.md §2).
        tilingRet = mvn_v2_host::ComputeBranch3Tiling(in, *td);
    } else if (useGroup && !fuse.isTailR) {
        // Branch-4 (group-tail-A, A×R 2D 分核, DESIGN-BRANCH-4.md §2).
        tilingRet = mvn_v2_host::ComputeBranch4Tiling(in, *td);
    } else if (fuse.isTailR) {
        tilingRet = mvn_v2_host::ComputeBranch0Tiling(in, *td);
    } else {
        tilingRet = mvn_v2_host::ComputeBranch1Tiling(in, *td);
    }
    if (tilingRet != 0) {
        OP_LOGE(context->GetNodeName(), "ComputeBranchTiling failed (isTailR=%d useGroup=%d ret=%d)", fuse.isTailR,
                useGroup, tilingRet);
        return ge::GRAPH_FAILED;
    }

    // --- Tiling key (4-D → RANK_4 specialization), blockDim, workspace ---
    context->SetTilingKey(GET_TPL_TILING_KEY(MVN_V2_RANK_4));

    size_t* ws = context->GetWorkspaceSizes(1);
    if (useGroup) {
        // Group branch-3 (tail-R) / branch-4 (tail-A): usedCoreNum = numBlocks
        //   (2D split, DO NOT override); workspace = sysWs + rGroupCnt × aTotal ×
        //   sizeof(float) (Phase 1 partial reduce writes [rGroupCnt, aTotal] fp32
        //   dense, §8.2); SetScheduleMode(1) for cross-core SyncAll (Phase 1 → Phase 2).
        context->SetScheduleMode(1);
        context->SetBlockDim(static_cast<uint32_t>(td->usedCoreNum));
        int64_t aTotal = 1;
        for (int i = 0; i < td->axisNum; i += 2)
            aTotal *= td->axisShape[i];
        size_t sysWs = static_cast<size_t>(ap.GetLibApiWorkSpaceSize());
        size_t usrWs = static_cast<size_t>(td->rGroupCnt) * static_cast<size_t>(aTotal) * sizeof(float);
        ws[0] = sysWs + usrWs;
        OP_LOGI(context->GetNodeName(),
                "Mvnv2Tiling(group-tail-%c): shape=[%ld,%ld,%ld,%ld] axes=%zu dtype=%d eps=%g "
                "coreNum=%d axisNum=%d aLoopCnt=%ld rLoopCnt=%ld rGroupCnt=%ld aTotal=%ld "
                "usedCoreNum=%d usrWs=%zu",
                fuse.isTailR ? 'R' : 'A', shape[0], shape[1], shape[2], shape[3], axesVec.size(), (int)dtype, eps,
                coreNum, td->axisNum, td->aLoopCntTotal, td->rLoopCntTotal, td->rGroupCnt, aTotal, td->usedCoreNum,
                usrWs);
    } else {
        // Normal branch-0/1: override usedCoreNum for per-group kernel: full
        //   core parallelism across reduction groups (realGroups = product of
        //   A-axis shapes). No user workspace (system workspace only).
        int64_t realGroups = 1;
        for (int i = 0; i < td->axisNum; i += 2)
            realGroups *= td->axisShape[i];
        int32_t grpCores = (realGroups < coreNum) ? static_cast<int32_t>(realGroups) : coreNum;
        if (grpCores < 1)
            grpCores = 1;
        td->usedCoreNum = grpCores;
        context->SetBlockDim(static_cast<uint32_t>(td->usedCoreNum));
        ws[0] = static_cast<size_t>(ap.GetLibApiWorkSpaceSize());
        OP_LOGI(context->GetNodeName(),
                "Mvnv2Tiling: shape=[%ld,%ld,%ld,%ld] axes=%zu dtype=%d eps=%g coreNum=%d "
                "axisNum=%d realGroups=%ld usedCoreNum=%d rUbFactor=%ld rLoopCnt=%ld",
                shape[0], shape[1], shape[2], shape[3], axesVec.size(), (int)dtype, eps, coreNum, td->axisNum,
                realGroups, td->usedCoreNum, td->rUbFactor,
                (td->rUbFactor > 0) ? (td->axisShape[td->axisNum - 1] + td->rUbFactor - 1) / td->rUbFactor : 0);
    }

    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// TilingPrepareForMvnV2 — compile-time platform info capture.
// ---------------------------------------------------------------------------
ge::graphStatus TilingPrepareForMvnV2(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    auto compileInfo = context->GetCompiledInfo<MvnV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto ap = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ap.GetCoreNumAiv();
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// Register tiling functions with CANN.
//   Note: op_host/mvn_v2_def.cpp also calls AICore().SetTiling(optiling::TilingFunc)
//   (a minimal stub). The IMPL_OP_OPTILING(...).Tiling(TilingFuncMvnV2) here
//   overrides that stub at link time, so TilingFuncMvnV2 is the active tiling.
// ---------------------------------------------------------------------------
IMPL_OP_OPTILING(MvnV2).Tiling(TilingFuncMvnV2).TilingParse<MvnV2CompileInfo>(TilingPrepareForMvnV2);

} // namespace optiling
