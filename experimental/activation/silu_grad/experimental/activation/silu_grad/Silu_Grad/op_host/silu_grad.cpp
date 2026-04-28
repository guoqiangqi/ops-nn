/**
 * @file silu_grad.cpp
 */
#include "silu_grad_tiling.h"
#include "register/op_def_registry.h"
#include "graph/utils/type_utils.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
constexpr uint32_t BLOCK_SIZE = 32;
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    SiluGradTilingData tiling;
    uint32_t sizeofdatatype = 4;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto socVersion = ascendcPlatform.GetSocVersion();

    uint64_t ub_size;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    auto aivNum = ascendcPlatform.GetCoreNum();

    uint32_t totalLength = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    auto dt = context->GetInputDesc(0)->GetDataType();

    uint32_t ubDataNumber = 0;
    if (dt == ge::DT_FLOAT16 || dt == ge::DT_BF16) {
        sizeofdatatype = 2;
        ubDataNumber = 30;  // float16/bf16需要30个缓冲区
    } else if (dt == ge::DT_FLOAT) {
        sizeofdatatype = 4;
        ubDataNumber = 24;  // float32需要24个缓冲区
    } else {
        return ge::GRAPH_FAILED;  // 不支持的数据类型
    }

    uint32_t ALIGN_NUM = BLOCK_SIZE / sizeofdatatype;
    
    uint32_t tileBlockNum = (ub_size / BLOCK_SIZE) / ubDataNumber;

    uint32_t tileDataNum = tileBlockNum * ALIGN_NUM;

    tileDataNum = tileDataNum >= 1 ? tileDataNum : 1;

    uint32_t block_size = tileDataNum * sizeofdatatype;

    uint32_t totalBytes = totalLength * sizeofdatatype;
    uint32_t totalBytesAlgin32 = (((totalBytes + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);
    uint32_t totalAlignedElements = totalBytesAlgin32 / sizeofdatatype;

    aivNum = (aivNum < totalAlignedElements / tileDataNum) ? aivNum : (totalAlignedElements / tileDataNum);
    aivNum = aivNum >= 1 ? aivNum : 1;

    uint32_t core_size = (totalAlignedElements / aivNum) / (ALIGN_NUM * 8) * (ALIGN_NUM * 8);
    uint32_t core_remain = totalAlignedElements - aivNum * core_size;

    tiling.set_totalLength(totalLength);
    tiling.set_ALIGN_NUM(ALIGN_NUM);
    tiling.set_tileDataNum(tileDataNum);
    tiling.set_block_size(block_size);
    tiling.set_aivNum(aivNum);
    tiling.set_core_size(core_size);
    tiling.set_core_remain(core_remain);
    tiling.set_ubDataNumber(ubDataNumber);
    tiling.set_sizeofdatatype(sizeofdatatype);

    context->SetBlockDim(aivNum);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* dy_shape = context->GetInputShape(0);
    const gert::Shape* x_shape = context->GetInputShape(1);
    gert::Shape* y_shape = context->GetOutputShape(0);

    int64_t dyRank = dy_shape->GetDimNum();
    int64_t xRank = x_shape->GetDimNum();
    
    if (dyRank != xRank) {
        return ge::GRAPH_FAILED;
    }
    
    for (int64_t i = 0; i < dyRank; i++) {
        if (dy_shape->GetDim(i) != x_shape->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }

    *y_shape = *dy_shape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto dyDataType = context->GetInputDataType(0);
    const auto xDataType = context->GetInputDataType(1);
    
    if (dyDataType != xDataType) {
        return ge::GRAPH_FAILED;
    }
    
    context->SetOutputDataType(0, dyDataType);
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class SiluGrad : public OpDef {
public:
    explicit SiluGrad(const char* name) : OpDef(name)
    {
        this->Input("dy")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend310b")
            .AddConfig("ascend910b")
            .AddConfig("ascend910")
            .AddConfig("ascend310p");
    }
};

OP_ADD(SiluGrad);
}