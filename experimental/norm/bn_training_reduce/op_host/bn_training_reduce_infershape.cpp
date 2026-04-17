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
    size_t channel_axis = 0;
    size_t dim_num = x_shape->GetDimNum();

    if (dim_num > 0) {
        if (format == ge::FORMAT_NHWC) {
            channel_axis = dim_num - 1;
            channels_val = x_shape->GetDim(dim_num - 1);
        } else if (format == ge::FORMAT_NCHW) {
            channel_axis = dim_num > 1 ? 1 : 0;
            channels_val = dim_num > 1 ? x_shape->GetDim(1) : 1;
        } else if (format == ge::FORMAT_NCDHW) {
            channel_axis = dim_num > 1 ? 1 : 0;
            channels_val = dim_num > 1 ? x_shape->GetDim(1) : 1;
        } else if (format == ge::FORMAT_NC1HWC0) {
            channel_axis = dim_num > 1 ? 1 : 0;
            channels_val = dim_num > 1 ? x_shape->GetDim(1) : 1;
        } else if (format == ge::FORMAT_NDC1HWC0) {
            channel_axis = dim_num > 2 ? 2 : 0;
            channels_val = dim_num > 2 ? x_shape->GetDim(2) : 1;
        } else {
            // FORMAT_ND fallback: treat rank>=2 as NCHW/NCDHW-style channel axis at dim1
            channel_axis = dim_num >= 2 ? 1 : 0;
            channels_val = x_shape->GetDim(channel_axis);
        }
    }
    
    auto set_keep_dims_output = [&](gert::Shape* out_shape) {
        if (out_shape == nullptr) {
            return;
        }
        if (dim_num == 0) {
            out_shape->SetDimNum(1);
            out_shape->SetDim(0, channels_val);
            return;
        }
        out_shape->SetDimNum(dim_num);
        for (size_t i = 0; i < dim_num; ++i) {
            out_shape->SetDim(i, i == channel_axis ? channels_val : 1);
        }
    };

    auto out_shape0 = context->GetOutputShape(0);
    set_keep_dims_output(out_shape0);
    
    auto out_shape1 = context->GetOutputShape(1);
    set_keep_dims_output(out_shape1);
    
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
