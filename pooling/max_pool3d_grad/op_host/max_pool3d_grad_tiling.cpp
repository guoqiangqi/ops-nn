#include "tiling_base/tiling_templates_registry.h"
#include "max_pool3d_grad_tiling.h"

namespace optiling {

static ge::graphStatus Tiling4MaxPool3DGrad(gert::TilingContext* context)
{
    return Ops::NN::Optiling::tilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingPrepare4MaxPool3DGrad(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Enter TilingPrepare4MaxPool3DGrad.");
    fe::platFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(context, "platformInfoPtr is null"), return ge::GRAPH_FAILED);

    auto compileInfoPtr = context->GetCompiledInfo<Tiling4MaxPool3DGradCompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context, "compileInfoPtr is null"), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MaxPool3DGrad)
    .Tiling(Tiling4MaxPool3DGrad)
    .TilingParse<Tiling4MaxPool3DGradCompileInfo>(TilingPrepare4MaxPool3DGrad);
}