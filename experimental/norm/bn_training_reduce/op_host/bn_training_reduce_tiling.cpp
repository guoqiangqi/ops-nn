#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "../op_kernel/bn_training_reduce_tiling_data.h"
#include "../op_kernel/bn_training_reduce_tiling_key.h"

#include <algorithm>

namespace optiling {
namespace {
constexpr uint32_t CHANNEL_ALIGN_BLOCK = 8; // 32 Byte / sizeof(float)
constexpr uint32_t T_SMALL = 1024;

inline uint32_t SafeDim(const gert::Shape &shape, size_t idx)
{
    if (idx >= shape.GetDimNum()) {
        return 1;
    }
    return static_cast<uint32_t>(shape.GetDim(idx));
}

inline uint32_t SafeMul(uint32_t a, uint32_t b)
{
    if (a == 0 || b == 0) {
        return 0;
    }
    return a * b;
}

inline uint32_t CeilDiv(uint32_t a, uint32_t b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
  auto x_shape = context->GetInputShape(0)->GetStorageShape();
  auto format = context->GetInputTensor(0)->GetOriginFormat();
  auto dtype = context->GetInputTensor(0)->GetDataType();
  
  const size_t dim_num = x_shape.GetDimNum();
  uint32_t n = SafeDim(x_shape, 0);
  uint32_t c = SafeDim(x_shape, 1);
  uint32_t d = 1;
  uint32_t h = 1;
  uint32_t w = 1;
  uint32_t c0 = 1;

  uint32_t channels_val = 1;
  uint32_t reduce_val = 1;
  uint32_t format_group = 0;
  uint32_t format_id = 0;

  if (format == ge::FORMAT_NCHW) {
      format_id = 1;
      c = SafeDim(x_shape, 1);
      h = SafeDim(x_shape, 2);
      w = SafeDim(x_shape, 3);
      channels_val = c;
      reduce_val = SafeMul(n, SafeMul(h, w));
  } else if (format == ge::FORMAT_NHWC) {
      format_id = 2;
      h = SafeDim(x_shape, 1);
      w = SafeDim(x_shape, 2);
      c = SafeDim(x_shape, 3);
      channels_val = c;
      reduce_val = SafeMul(n, SafeMul(h, w));
  } else if (format == ge::FORMAT_NCDHW) {
      format_id = 3;
      c = SafeDim(x_shape, 1);
      d = SafeDim(x_shape, 2);
      h = SafeDim(x_shape, 3);
      w = SafeDim(x_shape, 4);
      channels_val = c;
      reduce_val = SafeMul(n, SafeMul(d, SafeMul(h, w)));
  } else if (format == ge::FORMAT_NC1HWC0) {
      format_id = 4;
      format_group = 1;
      c = SafeDim(x_shape, 1); // C1
      h = SafeDim(x_shape, 2);
      w = SafeDim(x_shape, 3);
      c0 = SafeDim(x_shape, 4);
      channels_val = SafeMul(c, c0);
      reduce_val = SafeMul(n, SafeMul(h, w));
  } else if (format == ge::FORMAT_NDC1HWC0) {
      format_id = 5;
      format_group = 1;
      d = SafeDim(x_shape, 1);
      c = SafeDim(x_shape, 2); // C1
      h = SafeDim(x_shape, 3);
      w = SafeDim(x_shape, 4);
      c0 = SafeDim(x_shape, 5);
      channels_val = SafeMul(c, c0);
      reduce_val = SafeMul(n, SafeMul(d, SafeMul(h, w)));
  } else {
      // ND兜底：沿axis=0以外规约，保持历史UT兼容（channel=dim0）
      channels_val = (dim_num == 0) ? 1 : SafeDim(x_shape, 0);
      reduce_val = 1;
      for (size_t i = 1; i < dim_num; ++i) {
          reduce_val = SafeMul(reduce_val, SafeDim(x_shape, i));
      }
      if (dim_num == 0) {
          reduce_val = 1;
      }
      c = channels_val;
      n = 1;
      d = 1;
      h = 1;
      w = reduce_val;
      c0 = 1;
  }

  auto platformInfo = context->GetPlatformInfo();
  if (platformInfo == nullptr) {
      return ge::GRAPH_FAILED;
  }
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
  uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
  if (aivNum == 0) {
      aivNum = ascendcPlatform.GetCoreNumAic();
  }

  const uint32_t channel_block_num = std::max<uint32_t>(1, CeilDiv(channels_val, CHANNEL_ALIGN_BLOCK));
  uint32_t core_used = std::min<uint32_t>(aivNum == 0 ? 1 : aivNum, channel_block_num);
  core_used = std::max<uint32_t>(1, core_used);

  // core_data/core_tail/tail_chan在kernel中解释为“按8通道块划分后的块数”
  const uint32_t q = channel_block_num / core_used;
  const uint32_t r = channel_block_num % core_used;
  const uint32_t core_data = q + 1;
  const uint32_t core_tail = q;
  const uint32_t tail_chan = r;

  uint32_t input_bytes = 4;
  uint32_t castFlag = 0;
  uint32_t dtype_id = BNTR_DTYPE_FP32;
  if (dtype == ge::DT_FLOAT16) {
      input_bytes = 2;
      castFlag = 1;
      dtype_id = BNTR_DTYPE_FP16;
  } else if (dtype == ge::DT_BF16) {
      input_bytes = 2;
      castFlag = 1;
      dtype_id = BNTR_DTYPE_BF16;
  }
  
  uint64_t ub_size;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);

  // tile估算：输入 + x^2 + 累计临时，优先双缓冲
  constexpr uint32_t acc_bytes = 4;
  const uint32_t k_buf = 2;
  const uint32_t k_temp = (castFlag == 1) ? 2 : 1;
  uint32_t tile_elem = static_cast<uint32_t>(ub_size / (k_buf * (input_bytes + k_temp * acc_bytes)));
  uint32_t align_size = std::max<uint32_t>(1, 32 / std::max<uint32_t>(1, input_bytes));
  uint32_t tile_elem_aligned = (tile_elem / align_size) * align_size;

  uint32_t tile_len = 0;
  uint32_t is_double_buffer = 1;

  if (tile_elem_aligned == 0) {
      tile_elem_aligned = align_size;
  }

  if (tile_elem_aligned >= std::max<uint32_t>(1, reduce_val)) {
      is_double_buffer = 0;
      tile_len = std::max<uint32_t>(1, reduce_val);
  } else {
      tile_len = tile_elem_aligned;
  }

  uint32_t tile_num = (tile_len == 0) ? 0 : (reduce_val / tile_len);
  uint32_t tail_len = (tile_len == 0) ? reduce_val : (reduce_val % tile_len);

  uint32_t sizeClass = reduce_val > T_SMALL ? 1 : 0;
  uint32_t tilingKey = format_group * 4 + castFlag * 2 + sizeClass;

  context->SetTilingKey(tilingKey);

  BnTrainingReduceTilingData tiling;
  tiling.set_core_num(core_used);
  tiling.set_channels(channels_val);
  tiling.set_reduceDim(reduce_val);
  tiling.set_core_data(core_data);
  tiling.set_core_tail(core_tail);
  tiling.set_tail_chan(tail_chan);
  tiling.set_channel_block(CHANNEL_ALIGN_BLOCK);
  tiling.set_tile_num(tile_num);
  tiling.set_tile_len(tile_len);
  tiling.set_tail_len(tail_len);
  tiling.set_is_double_buffer(is_double_buffer);
  tiling.set_dtype_id(dtype_id);
    tiling.set_format_id(format_id);
  tiling.set_n_dim(n);
  tiling.set_c_dim(c);
  tiling.set_d_dim(d);
  tiling.set_h_dim(h);
  tiling.set_w_dim(w);
  tiling.set_c0_dim(c0);
  
  context->SetBlockDim(core_used);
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
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_NHWC, ge::FORMAT_NHWC, ge::FORMAT_NHWC})
            .UnknownShapeFormat({ge::FORMAT_NHWC, ge::FORMAT_NHWC, ge::FORMAT_NHWC})
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_NCDHW, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW})
            .UnknownShapeFormat({ge::FORMAT_NCDHW, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW})
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0})
            .UnknownShapeFormat({ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0})
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0})
            .UnknownShapeFormat({ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0});
        this->Output("sum")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_NHWC, ge::FORMAT_NHWC, ge::FORMAT_NHWC})
            .UnknownShapeFormat({ge::FORMAT_NHWC, ge::FORMAT_NHWC, ge::FORMAT_NHWC})
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_NCDHW, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW})
            .UnknownShapeFormat({ge::FORMAT_NCDHW, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW})
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0})
            .UnknownShapeFormat({ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0})
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0})
            .UnknownShapeFormat({ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0});
        this->Output("squareSum")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_NHWC, ge::FORMAT_NHWC, ge::FORMAT_NHWC})
            .UnknownShapeFormat({ge::FORMAT_NHWC, ge::FORMAT_NHWC, ge::FORMAT_NHWC})
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_NCDHW, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW})
            .UnknownShapeFormat({ge::FORMAT_NCDHW, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW})
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0})
            .UnknownShapeFormat({ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0})
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0})
            .UnknownShapeFormat({ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0, ge::FORMAT_NDC1HWC0});
        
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
