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
constexpr uint64_t UB_RESERVED_BYTES = 256;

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

inline uint32_t RoundDownAlign(uint32_t v, uint32_t align)
{
    if (align == 0) {
        return v;
    }
    return (v / align) * align;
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

  uint64_t ub_size = 0;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
  if (ub_size == 0) {
      ub_size = 64 * 1024;
  }

  uint32_t align_elem = std::max<uint32_t>(1U, 32U / input_bytes);
  uint32_t buffer_num = (reduce_val > T_SMALL) ? 2U : 1U;
  uint64_t ub_usable = (ub_size > UB_RESERVED_BYTES) ? (ub_size - UB_RESERVED_BYTES) : ub_size;
  uint64_t max_elem_u64 = ub_usable / (static_cast<uint64_t>(buffer_num) * static_cast<uint64_t>(input_bytes));
  uint32_t reduce_tile = static_cast<uint32_t>(std::max<uint64_t>(1ULL, max_elem_u64));
  reduce_tile = RoundDownAlign(reduce_tile, align_elem);
  if (reduce_tile == 0) {
      reduce_tile = align_elem;
  }
  if (reduce_val > 0) {
      reduce_tile = std::min<uint32_t>(reduce_tile, reduce_val);
  }
  uint32_t reduce_tile_num = (reduce_val == 0) ? 1 : CeilDiv(reduce_val, reduce_tile);
  uint32_t reduce_tail = (reduce_val == 0) ? 0 : (reduce_val % reduce_tile);
  uint32_t use_double_buffer = (buffer_num == 2U && reduce_val > reduce_tile) ? 1U : 0U;

  uint32_t sizeClass = reduce_val > T_SMALL ? 1 : 0;
  uint32_t tilingKey = format_group * 4 + castFlag * 2 + sizeClass;

  context->SetTilingKey(tilingKey);

  BnTrainingReduceTilingData tiling;
  tiling.set_core_num(core_used);
  tiling.set_channels(channels_val);
  tiling.set_reduceDim(reduce_val);
    tiling.set_reduce_tile(reduce_tile);
    tiling.set_reduce_tile_num(reduce_tile_num);
    tiling.set_reduce_tail(reduce_tail);
    tiling.set_use_double_buffer(use_double_buffer);
  tiling.set_core_data(core_data);
  tiling.set_core_tail(core_tail);
  tiling.set_tail_chan(tail_chan);
  tiling.set_channel_block(CHANNEL_ALIGN_BLOCK);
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
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("squareSum")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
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
