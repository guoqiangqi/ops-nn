#include "register/op_impl_registry.h"
#include "graph/tensor.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"

namespace ge {

ge::graphStatus InferShapeForBnTrainingReduce(gert::InferShapeContext* context) {
    auto x_shape = context->GetInputShape(0);
    auto x_tensor = context->GetInputTensor(0);
    
    if (x_shape == nullptr || x_tensor == nullptr) {
        return ge::GRAPH_FAILED;
    }
    
    auto format = x_tensor->GetStorageFormat();
    
    int64_t channels_val = 1;
    size_t dim_num = x_shape->GetDimNum();

    if (dim_num > 0) {
        if (format == ge::FORMAT_NHWC) {
            channels_val = x_shape->GetDim(dim_num - 1);
        } else if (format == ge::FORMAT_NCHW) {
            channels_val = dim_num > 1 ? x_shape->GetDim(1) : 1;
        } else if (format == ge::FORMAT_NCDHW) {
            channels_val = dim_num > 1 ? x_shape->GetDim(1) : 1;
        } else if (format == ge::FORMAT_NC1HWC0) {
            channels_val = dim_num > 1 ? x_shape->GetDim(1) : 1;
        } else if (format == ge::FORMAT_NDC1HWC0) {
            channels_val = dim_num > 2 ? x_shape->GetDim(2) : 1;
        } else {
            channels_val = x_shape->GetDim(0);
        }
    }
    
    auto out_shape0 = context->GetOutputShape(0);
    if (out_shape0 != nullptr) {
        out_shape0->SetDimNum(1);
        out_shape0->SetDim(0, channels_val);
    }
    
    auto out_shape1 = context->GetOutputShape(1);
    if (out_shape1 != nullptr) {
        out_shape1->SetDimNum(1);
        out_shape1->SetDim(0, channels_val);
    }
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeForBnTrainingReduce(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(BnTrainingReduce)
    .InferShape(InferShapeForBnTrainingReduce)
    .InferDataType(InferDataTypeForBnTrainingReduce);

}
