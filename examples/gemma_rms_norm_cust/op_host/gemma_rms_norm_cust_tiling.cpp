/*
 * gemma_rms_norm_cust_tiling.cpp (op_host wrapper)
 *
 * Phase 6 — TilingFunc 框架入口（thin wrapper）
 *
 * 实现策略：
 *   - tiling 真实逻辑在 ../../tiling/gemma_rms_norm_cust_tiling.cpp，
 *     通过 #include 引入到本 TU（保证 host UT 与框架编译共享同一份算法）。
 *   - 本文件提供 ops-nn 框架对接层：
 *       gert::TilingContext → tiling/TilingInput → TilingFuncImpl → POD
 */
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"

// Fix-B (Phase 5 v4)：SetTilingKey 改走 GET_TPL_TILING_KEY(RANK, isTailR)
// 维度顺序必须与 op_kernel/arch35/gemma_rms_norm_cust_struct.h 中
// ASCENDC_TPL_ARGS_DECL 的字面顺序一致：RANK 在前，isTailR 在后。
#include "ascendc/host_api/tiling/template_argument.h"
#include "../code/op_kernel/arch35/gemma_rms_norm_cust_struct.h"

// 直接引入 host-side tiling 算法实现（编译时合并到本 TU）
// 路径：examples/gemma_rms_norm_cust/op_host/  ->  examples/gemma_rms_norm_cust/tiling/
#include "../tiling/gemma_rms_norm_cust_tiling.h"
#include "../tiling/gemma_rms_norm_cust_tiling.cpp"

#include <cstring>
#include <new>
#include <vector>

namespace optiling {

struct GemmaRmsNormCustCompileInfo {};

static constexpr size_t IDX_X        = 0;
static constexpr size_t IDX_GAMMA    = 1;
static constexpr size_t ATTR_EPSILON = 0;

static gemma_rms_norm_cust::DType GeDtypeToLocal(ge::DataType dt) {
    using gemma_rms_norm_cust::DType;
    switch (dt) {
        case ge::DT_FLOAT:   return DType::kFp32;
        case ge::DT_FLOAT16: return DType::kFp16;
        case ge::DT_BF16:    return DType::kBf16;
        default:             return DType::kFp32;
    }
}

static ge::graphStatus GemmaRmsNormCustTilingFunc(gert::TilingContext* context) {
    OP_LOGD(context->GetNodeName(), "GemmaRmsNormCust tiling start");

    // ---------- 1) Platform info ----------
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"),
                return ge::GRAPH_FAILED);

    // ---------- 2) Inputs ----------
    auto inputX = context->GetInputShape(IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputGamma = context->GetInputShape(IDX_GAMMA);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputGamma);

    auto descX = context->GetInputDesc(IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, descX);
    auto descGamma = context->GetInputDesc(IDX_GAMMA);
    OP_CHECK_NULL_WITH_CONTEXT(context, descGamma);

    const auto& xShape     = inputX->GetStorageShape();
    const auto& gammaShape = inputGamma->GetStorageShape();

    gemma_rms_norm_cust::TilingInput in;
    const size_t xRank = xShape.GetDimNum();
    const size_t gRank = gammaShape.GetDimNum();
    in.xShape.resize(xRank);
    in.gammaShape.resize(gRank);
    for (size_t i = 0; i < xRank; ++i) in.xShape[i] = xShape.GetDim(i);
    for (size_t i = 0; i < gRank; ++i) in.gammaShape[i] = gammaShape.GetDim(i);

    in.xDtype     = GeDtypeToLocal(descX->GetDataType());
    in.gammaDtype = GeDtypeToLocal(descGamma->GetDataType());
    in.yDtype     = in.xDtype;
    in.rstdDtype  = gemma_rms_norm_cust::DType::kFp32;
    in.coreNum    = coreNum;

    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* epsPtr = attrs->GetAttrPointer<float>(ATTR_EPSILON);
        if (epsPtr != nullptr) {
            in.epsilon = static_cast<double>(*epsPtr);
        }
    }

    // ---------- 3) Workspace ----------
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = gemma_rms_norm_cust::GetWorkspaceSize(in);

    // ---------- 4) Pick template & run ----------
    using gemma_rms_norm_cust::TilingStatus;
    using TD4 = gemma_rms_norm_cust::GemmaRmsNormCustTilingData4;
    using TD8 = gemma_rms_norm_cust::GemmaRmsNormCustTilingData8;

    void*  tdBuf = context->GetRawTilingData()->GetData();
    size_t tdCap = context->GetRawTilingData()->GetCapacity();
    OP_CHECK_IF(tdCap < sizeof(TD8),
                OP_LOGE(context, "TilingData buffer too small: %zu < %zu",
                        tdCap, sizeof(TD8)),
                return ge::GRAPH_FAILED);

    TilingStatus st = TilingStatus::kTilingFail;
    if (xRank <= static_cast<size_t>(gemma_rms_norm_cust::kRankTemplateSmall)) {
        TD4* td4 = new (tdBuf) TD4{};
        st = gemma_rms_norm_cust::TilingFunc(in, *td4);
        context->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(td4->blockDim, 1)));
        // Fix-B (Phase 5 v4)：SetTilingKey 必须与 op_kernel TPL_SEL 注册的
        // RANK × isTailR 4 binary 严格对齐，否则 runtime 找不到 kernel binary。
        // 其他维度（rTotalBucket / dtypeX / usedCoreClass / isEmptyTensor）作为
        // TilingData 字段下发，kernel 端用运行期 if 分支处理。
        {
            uint64_t tiling_key = GET_TPL_TILING_KEY(
                static_cast<uint8_t>(gemma_rms_norm_cust::kRankTemplateSmall),
                static_cast<uint8_t>(td4->isTailR ? 1 : 0));
            context->SetTilingKey(tiling_key);
            td4->tilingKey = static_cast<int64_t>(tiling_key);  // 保持 td 字段与实际下发一致（host UT 可观测）
        }
        context->GetRawTilingData()->SetDataSize(sizeof(TD4));
    } else if (xRank <= static_cast<size_t>(gemma_rms_norm_cust::kRankTemplateLarge)) {
        TD8* td8 = new (tdBuf) TD8{};
        st = gemma_rms_norm_cust::TilingFunc(in, *td8);
        context->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(td8->blockDim, 1)));
        {
            uint64_t tiling_key = GET_TPL_TILING_KEY(
                static_cast<uint8_t>(gemma_rms_norm_cust::kRankTemplateLarge),
                static_cast<uint8_t>(td8->isTailR ? 1 : 0));
            context->SetTilingKey(tiling_key);
            td8->tilingKey = static_cast<int64_t>(tiling_key);
        }
        context->GetRawTilingData()->SetDataSize(sizeof(TD8));
    } else {
        OP_LOGE(context, "x.rank=%zu out of [1,8]", xRank);
        return ge::GRAPH_FAILED;
    }

    if (st != TilingStatus::kOk
        && st != TilingStatus::kEmptyA
        && st != TilingStatus::kEmptyR) {
        OP_LOGE(context, "TilingFunc failed, status=%d",
                static_cast<int>(st));
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(context->GetNodeName(), "GemmaRmsNormCust tiling done");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGemmaRmsNormCust(
    [[maybe_unused]] gert::TilingParseContext* context) {
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GemmaRmsNormCust)
    .Tiling(GemmaRmsNormCustTilingFunc)
    .TilingParse<GemmaRmsNormCustCompileInfo>(TilingParseForGemmaRmsNormCust);

}  // namespace optiling
