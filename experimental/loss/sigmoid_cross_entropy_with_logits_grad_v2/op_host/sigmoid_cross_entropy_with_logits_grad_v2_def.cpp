#include "register/op_def_registry.h"
#include <cstdio>

namespace ge {
// 1. 实现 Shape 推导函数
static graphStatus InferShape(gert::InferShapeContext* context)
{
    fprintf(stdout, "XXXXXX-SigmoidCrossEntropyWithLogitsGradV2-XXXXXX\n");
    fflush(stdout);
    const gert::Shape* x_shape = context->GetInputShape(0);
    gert::Shape* out_shape = context->GetOutputShape(0);
    if (x_shape == nullptr || out_shape == nullptr) {
        return GRAPH_FAILED;
    }
    *out_shape = *x_shape;
    return GRAPH_SUCCESS;
}

// 2. 实现 DataType 推导函数
static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const auto input_type = context->GetInputDataType(0);
    context->SetOutputDataType(0, input_type);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {

class SigmoidCrossEntropyWithLogitsGradV2 : public OpDef {
public:
    explicit SigmoidCrossEntropyWithLogitsGradV2(const char* name) : OpDef(name)
    {
        // 1. 必选输入
        this->Input("predict")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            
        this->Input("target")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            
        this->Input("dout")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // 2. 可选输入
        this->Input("weight")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->Input("pos_weight")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // 3. 输出
        this->Output("gradient")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // 4. 属性
        this->Attr("reduction")
            .AttrType(OPTIONAL)
            .String("mean");

        // 5. 绑定推导函数 (链接到 infer_shape.cpp 中的实现)
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        // 6. 配置支持的芯片与 kernel 映射
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "sigmoid_cross_entropy_with_logits_grad_v2");
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};

// 注册算子
OP_ADD(SigmoidCrossEntropyWithLogitsGradV2);

} // namespace ops