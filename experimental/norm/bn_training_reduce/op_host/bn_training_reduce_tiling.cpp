#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(BnTrainingReduceTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, core_num);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BnTrainingReduce, BnTrainingReduceTilingData)
}

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
  BnTrainingReduceTilingData tiling;
  tiling.set_core_num(1);
  context->SetBlockDim(1);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
  return ge::GRAPH_SUCCESS;
}
}
namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context) { return GRAPH_SUCCESS; }
}

namespace ops {
class BnTrainingReduce_experimental : public OpDef {
public:
    explicit BnTrainingReduce_experimental(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("sum")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("square_sum")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType([](gert::InferDataTypeContext *context) -> ge::graphStatus {
            context->SetOutputDataType(0, ge::DT_FLOAT);
            context->SetOutputDataType(1, ge::DT_FLOAT);
            return ge::GRAPH_SUCCESS;
        });

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        //this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(BnTrainingReduce_experimental);
}
