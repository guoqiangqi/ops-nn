#include <algorithm>
#include <cstdint>
#include <vector>
#include <set>

#include "log/log.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/softmax_grad_tiling_data.h"
#include "../op_kernel/softmax_grad_tiling_key.h"
#include "register/op_impl_registry.h"              // ✅ 提供 IMPL_OP_OPTILING


namespace optiling {

using namespace Ops::NN::OpTiling;

constexpr uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U; // 参考 relu_v2（保守）
constexpr uint32_t SOFTMAX_GRAD_MAX_TILE = 1024;      // 必须与 kernel 侧 PP_ELEMENT_NUM 一致

struct SoftmaxGradCompileInfo {};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is invalid"), return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// 读取 axes 属性（你原来的实现可沿用，我这里假定你保留 GetAxesAttr/ComputeNAndDFromShapeAndAxes/GetShapeInfo）
static ge::graphStatus GetAxesAttr(gert::TilingContext *context,
                                   const gert::Shape &shape,
                                   std::vector<int64_t> &axes)
{
    axes.clear();
    const auto *attrs = context->GetAttrs();
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    OP_CHECK_IF(rank <= 0, OP_LOGE(context, "invalid rank"), return ge::GRAPH_FAILED);

    if (attrs == nullptr || attrs->GetAttrNum() == 0) {
        axes.push_back(rank - 1);
        return ge::GRAPH_SUCCESS;
    }

    const size_t axesIndex = 0;
    if (axesIndex >= attrs->GetAttrNum()) {
        axes.push_back(rank - 1);
        return ge::GRAPH_SUCCESS;
    }

    const auto *axesVec = attrs->GetListInt(axesIndex);
    if (axesVec == nullptr || axesVec->GetSize() == 0) {
        axes.push_back(rank - 1);
        return ge::GRAPH_SUCCESS;
    }

    const int64_t *data = axesVec->GetData();
    const size_t   size = axesVec->GetSize();
    axes.assign(data, data + size);

    for (auto &a : axes) {
        if (a < 0) a += rank;
        OP_CHECK_IF(a < 0 || a >= rank, OP_LOGE(context, "axis out of range"), return ge::GRAPH_FAILED);
    }

    std::sort(axes.begin(), axes.end());
    axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ComputeNAndDFromShapeAndAxes(gert::TilingContext *context,
                                                    const gert::Shape &shape,
                                                    const std::vector<int64_t> &axes,
                                                    int64_t &batchSize,
                                                    int64_t &lastDimSize)
{
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    OP_CHECK_IF(rank <= 0, OP_LOGE(context, "invalid rank"), return ge::GRAPH_FAILED);

    std::vector<bool> isAxis(static_cast<size_t>(rank), false);
    for (auto a : axes) isAxis[static_cast<size_t>(a)] = true;

    batchSize = 1;
    lastDimSize = 1;
    for (int64_t i = 0; i < rank; ++i) {
        int64_t dim = shape.GetDim(static_cast<size_t>(i));
        int64_t d = (dim > 0) ? dim : 1;
        if (isAxis[static_cast<size_t>(i)]) lastDimSize *= d;
        else batchSize *= d;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetShapeInfo(gert::TilingContext *context,
                                    int64_t &batchSize,
                                    int64_t &lastDimSize)
{
    const auto *storageShape = context->GetInputShape(0); // input0=softmax
    OP_CHECK_NULL_WITH_CONTEXT(context, storageShape);

    const gert::Shape &originShape = storageShape->GetOriginShape();
    OP_CHECK_IF(originShape.GetDimNum() == 0, OP_LOGE(context, "rank=0"), return ge::GRAPH_FAILED);

    std::vector<int64_t> axes;
    OP_CHECK_IF(GetAxesAttr(context, originShape, axes) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetAxesAttr failed"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(ComputeNAndDFromShapeAndAxes(context, originShape, axes, batchSize, lastDimSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ComputeNAndD failed"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);

    // 参考 relu_v2：预留一块较大的 sys ws（保守做法）
    currentWorkspace[0] = WS_SYS_SIZE + static_cast<size_t>(sysWorkspaceSize);
    return ge::GRAPH_SUCCESS;
}

static uint32_t CalcTileSize(uint64_t ubSize, uint32_t typeBytes, int64_t lastDimSize)
{
    // kernel UB 使用 4 段：2*T + 2*float
    // perElem = 2*typeBytes + 2*4
    uint64_t perElem = 2ULL * static_cast<uint64_t>(typeBytes) + 8ULL;

    // 留一点安全余量
    uint64_t usable = (ubSize > 1024ULL) ? (ubSize - 1024ULL) : ubSize;
    uint64_t maxElem = (perElem == 0) ? 1ULL : (usable / perElem);
    if (maxElem == 0) maxElem = 1ULL;

    maxElem = std::min<uint64_t>(maxElem, SOFTMAX_GRAD_MAX_TILE);
    uint64_t d = static_cast<uint64_t>((lastDimSize > 0) ? lastDimSize : 1);
    maxElem = std::min<uint64_t>(maxElem, d);

    return static_cast<uint32_t>(maxElem);
}

static ge::graphStatus SoftmaxGradTilingFunc(gert::TilingContext *context)
{
    // 1) platform
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2) shape
    int64_t batchSize = 0;
    int64_t lastDimSize = 0;
    OP_CHECK_IF(GetShapeInfo(context, batchSize, lastDimSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeInfo error"), return ge::GRAPH_FAILED);

    // empty guard
    if (batchSize <= 0 || lastDimSize <= 0) {
        auto *tilingData = context->GetTilingData<SoftmaxGradTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
        memset_s(tilingData, sizeof(SoftmaxGradTilingData), 0, sizeof(SoftmaxGradTilingData));
        context->SetBlockDim(1);
        context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_GRAD_TPL_SCH_MODE_FP16));
        (void)GetWorkspaceSize(context);
        return ge::GRAPH_SUCCESS;
    }

    // 3) dtype -> tiling key
    auto *inDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inDesc);
    ge::DataType dt = inDesc->GetDataType();

    uint32_t typeBytes = 0;
    ge::TypeUtils::GetDataTypeLength(dt, typeBytes);
    OP_CHECK_IF(typeBytes == 0, OP_LOGE(context, "typeBytes=0"), return ge::GRAPH_FAILED);

    uint32_t tilingKey = SOFTMAX_GRAD_TPL_SCH_MODE_FP32;
    if (dt == ge::DT_FLOAT16) tilingKey = SOFTMAX_GRAD_TPL_SCH_MODE_FP16;
    else if (dt == ge::DT_FLOAT) tilingKey = SOFTMAX_GRAD_TPL_SCH_MODE_FP32;
    else if (dt == ge::DT_BF16) tilingKey = SOFTMAX_GRAD_TPL_SCH_MODE_BF16;
    else {
        OP_LOGE(context, "unsupported dtype");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(GET_TPL_TILING_KEY(tilingKey));

    // 4) core num
    uint64_t useCore = std::min<uint64_t>(static_cast<uint64_t>(batchSize),
                                         static_cast<uint64_t>(coreNum));
    if (useCore == 0) useCore = 1;

    // 5) tile size (<=1024, <=D, <=UB上限)
    uint32_t tileSize = CalcTileSize(ubSize, typeBytes, lastDimSize);
    if (tileSize == 0) tileSize = 1;

    auto *tilingData = context->GetTilingData<SoftmaxGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    OP_CHECK_IF(memset_s(tilingData, sizeof(SoftmaxGradTilingData), 0, sizeof(SoftmaxGradTilingData)) != EOK,
                OP_LOGE(context, "memset tilingData error"), return ge::GRAPH_FAILED);

    tilingData->batchSize   = batchSize;
    tilingData->lastDimSize = lastDimSize;
    tilingData->needCoreNum = static_cast<uint32_t>(useCore);
    tilingData->tileSize    = tileSize;

    // 6) workspace + blockdim
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    context->SetBlockDim(static_cast<uint32_t>(useCore));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmaxGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SoftmaxGrad)
    .Tiling(SoftmaxGradTilingFunc)
    .TilingParse<SoftmaxGradCompileInfo>(TilingParseForSoftmaxGrad);

} // namespace optiling
