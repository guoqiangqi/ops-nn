#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(BnTrainingReduceTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, core_num);
  TILING_DATA_FIELD_DEF(uint32_t, channels);
  TILING_DATA_FIELD_DEF(uint32_t, reduceDim);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BnTrainingReduce, BnTrainingReduceTilingData)
}

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
  auto x_shape = context->GetInputShape(0)->GetStorageShape();
  auto format = context->GetInputTensor(0)->GetOriginFormat();
  
  uint32_t channels_val = 1;
  uint32_t reduce_val = 1;
  size_t dim_num = x_shape.GetDimNum();

  if (dim_num > 0) {
      if (format == ge::FORMAT_NHWC) {
          channels_val = x_shape.GetDim(dim_num - 1);
          for (size_t i = 0; i < dim_num - 1; ++i) {
              reduce_val *= x_shape.GetDim(i);
          }
      } else if (format == ge::FORMAT_NCHW) {
          channels_val = dim_num > 1 ? x_shape.GetDim(1) : 1;
          if (dim_num > 3) {
              reduce_val = x_shape.GetDim(0) * x_shape.GetDim(2) * x_shape.GetDim(3);
          }
      } else if (format == ge::FORMAT_NC1HWC0) {
          channels_val = dim_num > 1 ? x_shape.GetDim(1) : 1;
          if (dim_num > 3) {
              reduce_val = x_shape.GetDim(0) * x_shape.GetDim(2) * x_shape.GetDim(3);
          }
      } else if (format == ge::FORMAT_NCDHW) {
          channels_val = dim_num > 1 ? x_shape.GetDim(1) : 1;
          if (dim_num > 4) {
              reduce_val = x_shape.GetDim(0) * x_shape.GetDim(2) * x_shape.GetDim(3) * x_shape.GetDim(4);
          }
      } else if (format == ge::FORMAT_NDC1HWC0) {
          channels_val = dim_num > 2 ? x_shape.GetDim(2) : 1;
          if (dim_num > 4) {
              reduce_val = x_shape.GetDim(0) * x_shape.GetDim(1) * x_shape.GetDim(3) * x_shape.GetDim(4);
          }
      } else {
          // Default fallback (e.g. FORMAT_ND)
          channels_val = x_shape.GetDim(0);
          for (size_t i = 1; i < dim_num; ++i) {
              reduce_val *= x_shape.GetDim(i);
          }
      }
  }

  BnTrainingReduceTilingData tiling;
  tiling.set_core_num(1);
  tiling.set_channels(channels_val);
  tiling.set_reduceDim(reduce_val);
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
class BnTrainingReduce : public OpDef {
public:
    explicit BnTrainingReduce(const char* name) : OpDef(name)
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

OP_ADD(BnTrainingReduce);
}
