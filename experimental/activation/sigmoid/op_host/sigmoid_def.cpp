#include "tiling/platform/platform_ascendc.h"
#include "sigmoid_tiling.h"
#include "register/op_def_registry.h"
#include "graph/utils/type_utils.h"
#include "aclnn/opdev/platform.h"
#include "tiling_key_name.h"



// namespace ge {
// static ge::graphStatus InferShape(gert::InferShapeContext* context)
// {
//     const gert::Shape* x1_shape = context->GetInputShape(0);
//     gert::Shape* y_shape = context->GetOutputShape(0);
//     *y_shape = *x1_shape;
//     return GRAPH_SUCCESS;
// }
// static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
// {
// const auto inputDataType = context->GetInputDataType(0);
// context->SetOutputDataType(0, inputDataType);
// return ge::GRAPH_SUCCESS;
// }
// }


namespace ops {
class Sigmoid : public OpDef {
public:
    explicit Sigmoid(const char* name) : OpDef(name)
    {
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

        // this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        // this->AICore()
        //     .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(Sigmoid);
}