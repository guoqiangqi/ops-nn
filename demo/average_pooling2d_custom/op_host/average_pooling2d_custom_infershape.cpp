#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeAveragePooling2dCustom(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* yShape = context->GetOutputShape(0);

    int64_t batch = xShape->GetDim(0);
    int64_t height = xShape->GetDim(1);
    int64_t width = xShape->GetDim(2);
    int64_t channels = xShape->GetDim(3);

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* kernelSizePtr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* stridePtr = attrs->GetAttrPointer<int64_t>(1);
    const int64_t* paddingPtr = attrs->GetAttrPointer<int64_t>(2);

    int64_t kernelSize = *kernelSizePtr;
    int64_t stride = *stridePtr;
    int64_t padding = *paddingPtr;

    int64_t outH = (height + 2 * padding - kernelSize) / stride + 1;
    int64_t outW = (width + 2 * padding - kernelSize) / stride + 1;

    yShape->SetDimNum(4);
    yShape->SetDim(0, batch);
    yShape->SetDim(1, outH);
    yShape->SetDim(2, outW);
    yShape->SetDim(3, channels);

    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeAveragePooling2dCustom(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AveragePooling2dCustom)
    .InferShape(InferShapeAveragePooling2dCustom)
    .InferDataType(InferDataTypeAveragePooling2dCustom);
} // namespace ops
