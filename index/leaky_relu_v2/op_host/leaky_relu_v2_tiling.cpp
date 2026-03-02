#include "leaky_relu_v2_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t BLOCK_DIM = 16;
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

  LeakyReluV2TilingData tiling;
  const gert::StorageShape* x1_shape = context->GetInputShape(0);
  int32_t total_elems = 1;
  for (int i = 0; i < x1_shape->GetStorageShape().GetDimNum(); i++)
    total_elems *= x1_shape->GetStorageShape().GetDim(i);
  
  context->SetBlockDim(BLOCK_DIM);
  
  // Calculate elements per core
  uint32_t elementsPerCore = total_elems / BLOCK_DIM;
  
  // Tiling strategy
  uint32_t tileSize = 2048;
  uint32_t innerLoops = elementsPerCore / tileSize;
  
  // Get alpha attribute (first attribute, index 0)
  const gert::RuntimeAttrs* attrs = context->GetAttrs();
  const float* negativeSlope  = attrs->GetAttrPointer<float>(0);
  
  tiling.set_elementsPerCore(elementsPerCore);
  tiling.set_tileSize(tileSize);
  tiling.set_innerLoops(innerLoops);
  tiling.set_alpha(*negativeSlope);
  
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
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
const auto inputDataType = context->GetInputDataType(0);
context->SetOutputDataType(0, inputDataType);
return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class LeakyReluV2 : public OpDef {
public:
    explicit LeakyReluV2(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("negative_slope").AttrType(OPTIONAL).Float(0.01);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(LeakyReluV2);
}
