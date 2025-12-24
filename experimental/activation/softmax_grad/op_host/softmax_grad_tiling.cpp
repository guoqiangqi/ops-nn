#include <algorithm>
#include <cstdint>

#include "op_common/log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/softmax_grad_tiling_data.h"
#include "../op_kernel/softmax_grad_tiling_key.h"
#include "register/op_impl_registry.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U; // 跟 relu_v2 对齐

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetDimAttr(gert::TilingContext* context, int64_t rank, int64_t& axis)
{
    axis = -1; // 默认 -1
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > 0) {
        // dim 通常在 index 0（aclnnSoftmaxBackward 的第三个参数）
        const int64_t* p = attrs->GetInt(0);
        if (p != nullptr) axis = *p;
    }
    if (axis < 0) axis += rank;
    OP_CHECK_IF(axis < 0 || axis >= rank,
                OP_LOGE(context, "dim(axis)=%ld out of range [0,%ld)", axis, rank),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ComputeOuterAxisInner(gert::TilingContext* context,
                                            const gert::Shape& shape,
                                            int64_t axis,
                                            int64_t& outer,
                                            int64_t& axisSize,
                                            int64_t& inner)
{
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    outer = 1; inner = 1;

    for (int64_t i = 0; i < axis; ++i) {
        int64_t d = shape.GetDim(static_cast<size_t>(i));
        if (d <= 0) d = 1;
        outer *= d;
    }
    axisSize = shape.GetDim(static_cast<size_t>(axis));
    if (axisSize <= 0) axisSize = 1;

    for (int64_t i = axis + 1; i < rank; ++i) {
        int64_t d = shape.GetDim(static_cast<size_t>(i));
        if (d <= 0) d = 1;
        inner *= d;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SoftmaxGradTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 输入 shape（input0: gradOutput）
    const auto* inShape0 = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShape0);
    const gert::Shape& originShape = inShape0->GetOriginShape();
    int64_t rank = static_cast<int64_t>(originShape.GetDimNum());
    OP_CHECK_IF(rank <= 0, OP_LOGE(context, "rank invalid"), return ge::GRAPH_FAILED);

    // dtype
    const auto* inDesc0 = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inDesc0);
    ge::DataType dt = inDesc0->GetDataType();

    // dim
    int64_t axis = -1;
    OP_CHECK_IF(GetDimAttr(context, rank, axis) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetDimAttr error"), return ge::GRAPH_FAILED);

    int64_t outer = 0, axisSize = 0, inner = 0;
    OP_CHECK_IF(ComputeOuterAxisInner(context, originShape, axis, outer, axisSize, inner) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ComputeOuterAxisInner error"), return ge::GRAPH_FAILED);

    // workspace
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // tiling key：关键修复点（否则默认 key=0 一直走 fp16 kernel）
    if (dt == ge::DT_FLOAT16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_GRAD_TPL_SCH_MODE_FP16));
    } else if (dt == ge::DT_FLOAT) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_GRAD_TPL_SCH_MODE_FP32));
    } else if (dt == ge::DT_BF16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_GRAD_TPL_SCH_MODE_BF16));
    } else {
        OP_LOGE(context, "unsupported dtype");
        return ge::GRAPH_FAILED;
    }

    // core 分配：按 “row = outer*inner” 分
    int64_t rows = outer * inner;
    uint64_t coreNum64 = static_cast<uint64_t>(coreNum);
    uint64_t need = static_cast<uint64_t>(rows);
    if (need == 0) need = 1;
    if (coreNum64 > need) coreNum64 = need;
    if (coreNum64 == 0) coreNum64 = 1;

    uint32_t needCoreNum = static_cast<uint32_t>(coreNum64);

    // tileSize：axis 方向
    constexpr int32_t PP_ELEMENT_NUM = 1024;
    uint32_t tileSize = static_cast<uint32_t>(std::min<int64_t>(axisSize, PP_ELEMENT_NUM));
    if (tileSize == 0) tileSize = 1;

    auto* tilingData = context->GetTilingData<SoftmaxGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    tilingData->outer = outer;
    tilingData->axisSize = axisSize;
    tilingData->inner = inner;
    tilingData->needCoreNum = needCoreNum;
    tilingData->tileSize = tileSize;

    context->SetBlockDim(needCoreNum);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SoftmaxGrad).Tiling(SoftmaxGradTilingFunc);

} // namespace optiling
