#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(BnTrainingReduceTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, core_num);
    TILING_DATA_FIELD_DEF(uint32_t, channels);
    TILING_DATA_FIELD_DEF(uint32_t, reduceDim);
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, inner_size);
    TILING_DATA_FIELD_DEF(uint32_t, core_data);
    TILING_DATA_FIELD_DEF(uint32_t, core_tail);
    TILING_DATA_FIELD_DEF(uint32_t, tail_chan);
    TILING_DATA_FIELD_DEF(uint32_t, tile_num);
    TILING_DATA_FIELD_DEF(uint32_t, tile_len);
    TILING_DATA_FIELD_DEF(uint32_t, tail_len);
    TILING_DATA_FIELD_DEF(uint32_t, is_double_buffer);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BnTrainingReduce, BnTrainingReduceTilingData)
}

namespace optiling {
ge::graphStatus TilingFunc(gert::TilingContext* context) {
  auto x_shape = context->GetInputShape(0)->GetStorageShape();
  auto format = context->GetInputTensor(0)->GetOriginFormat();
  auto dtype = context->GetInputTensor(0)->GetDataType();
  
  uint32_t channels_val = 1;
  uint32_t reduce_val = 1;
    uint32_t batch_val = 1;
    uint32_t inner_val = 1;
  size_t dim_num = x_shape.GetDimNum();

  uint32_t formatGroup = 0;

  if (dim_num > 0) {
      if (format == ge::FORMAT_NHWC) {
          channels_val = x_shape.GetDim(dim_num - 1);
          for (size_t i = 0; i < dim_num - 1; ++i) {
              reduce_val *= x_shape.GetDim(i);
          }
      } else if (format == ge::FORMAT_NCHW) {
          batch_val = dim_num > 0 ? x_shape.GetDim(0) : 1;
          inner_val = 1;
          for (size_t i = 2; i < dim_num; ++i) {
              inner_val *= x_shape.GetDim(i);
          }
          channels_val = dim_num > 1 ? x_shape.GetDim(1) : 1;
          if (dim_num > 3) {
              reduce_val = x_shape.GetDim(0) * x_shape.GetDim(2) * x_shape.GetDim(3);
          } else {
             for (size_t i = 0; i < dim_num; ++i) {
                if(i != 1) reduce_val *= x_shape.GetDim(i);
             }
          }
      } else if (format == ge::FORMAT_NC1HWC0) {
          formatGroup = 1;
          batch_val = dim_num > 0 ? x_shape.GetDim(0) : 1;
          inner_val = 1;
          for (size_t i = 2; i < dim_num; ++i) {
              inner_val *= x_shape.GetDim(i);
          }
          channels_val = dim_num > 1 ? x_shape.GetDim(1) : 1;
          if (dim_num > 3) {
              reduce_val = x_shape.GetDim(0) * x_shape.GetDim(2) * x_shape.GetDim(3);
          }
      } else if (format == ge::FORMAT_NCDHW) {
          batch_val = dim_num > 0 ? x_shape.GetDim(0) : 1;
          inner_val = 1;
          for (size_t i = 2; i < dim_num; ++i) {
              inner_val *= x_shape.GetDim(i);
          }
          channels_val = dim_num > 1 ? x_shape.GetDim(1) : 1;
          if (dim_num > 4) {
              reduce_val = x_shape.GetDim(0) * x_shape.GetDim(2) * x_shape.GetDim(3) * x_shape.GetDim(4);
          }
      } else if (format == ge::FORMAT_NDC1HWC0) {
          formatGroup = 1;
          batch_val = dim_num > 0 ? x_shape.GetDim(0) : 1;
          inner_val = 1;
          for (size_t i = 1; i < dim_num; ++i) {
              if (i != 2) {
                  inner_val *= x_shape.GetDim(i);
              }
          }
          channels_val = dim_num > 2 ? x_shape.GetDim(2) : 1;
          if (dim_num > 4) {
              reduce_val = x_shape.GetDim(0) * x_shape.GetDim(1) * x_shape.GetDim(3) * x_shape.GetDim(4);
          }
      } else {
          // Default fallback (e.g. FORMAT_ND): use dim1 as channel for rank>=2 (NCHW/NCDHW convention)
          if (dim_num >= 2) {
              batch_val = x_shape.GetDim(0);
              inner_val = 1;
              for (size_t i = 2; i < dim_num; ++i) {
                  inner_val *= x_shape.GetDim(i);
              }
              channels_val = x_shape.GetDim(1);
              reduce_val = x_shape.GetDim(0);
              for (size_t i = 2; i < dim_num; ++i) {
                  reduce_val *= x_shape.GetDim(i);
              }
          } else {
              batch_val = 1;
              inner_val = 1;
              channels_val = x_shape.GetDim(0);
              reduce_val = 1;
          }
      }
  }

  if (batch_val == 0) {
      inner_val = reduce_val;
  }

  if (inner_val == 0 && batch_val != 0) {
      inner_val = reduce_val / batch_val;
  }

  auto platformInfo = context->GetPlatformInfo();
  if (platformInfo == nullptr) {
      return ge::GRAPH_FAILED;
  }
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
  uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
  if(aivNum == 0) aivNum = ascendcPlatform.GetCoreNumAic();

  uint32_t BLK_CHANNELS = 8;
  uint32_t total_blks = (channels_val + BLK_CHANNELS - 1) / BLK_CHANNELS;
  uint32_t core_used = aivNum > total_blks ? total_blks : aivNum;
  if(core_used == 0) core_used = 1;

  uint32_t core_data = channels_val / core_used;
  uint32_t core_tail = core_data;
  uint32_t tail_chan = channels_val % core_used;
  if(tail_chan > 0) {
      core_data += 1;
  }

  uint32_t B_in = 4;
  uint32_t castFlag = 0;
  if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
      B_in = 2;
      castFlag = 1;
  }
  
  uint64_t ub_size;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);

  uint32_t B_acc = 4;
  uint32_t k_temp = castFlag == 1 ? 1 : 0;
  // single buffer
  uint32_t k_buf_double = 2;
  uint32_t tile_elem_double = ub_size / (k_buf_double * (B_in + k_temp * B_acc + 1 * B_acc)); 
  // Add some space for sum, sq_sum output buffers
  
  uint32_t align_size = 32 / B_in; 
  uint32_t tile_elem_aligned = (tile_elem_double / align_size) * align_size;
  
  uint32_t tile_len;
  uint32_t is_double_buffer = 1;

  // Let's simplified limit memory
  tile_elem_aligned = ub_size / 2 / (sizeof(float)*3);
  tile_elem_aligned = (tile_elem_aligned / 32) * 32;

  if(tile_elem_aligned >= reduce_val) {
      is_double_buffer = 0;
      tile_len = (reduce_val + align_size - 1) / align_size * align_size;
  } else {
      tile_len = tile_elem_aligned;
  }

  uint32_t tile_num = reduce_val / tile_len;
  uint32_t tail_len = reduce_val % tile_len;

  uint32_t sizeClass = reduce_val > 1024 ? 1 : 0;
  uint32_t tilingKey = formatGroup * 4 + castFlag * 2 + sizeClass;

  if (dtype == ge::DT_FLOAT16) {
     tilingKey = 1;
  } else if (dtype == ge::DT_BF16) {
     tilingKey = 2;
  } else {
     tilingKey = 0;
  }

  context->SetTilingKey(tilingKey);

  BnTrainingReduceTilingData tiling;
  tiling.set_core_num(core_used);
  tiling.set_channels(channels_val);
  tiling.set_reduceDim(reduce_val);
    tiling.set_batch(batch_val);
    tiling.set_inner_size(inner_val);
  tiling.set_core_data(core_data);
  tiling.set_core_tail(core_tail);
  tiling.set_tail_chan(tail_chan);
  tiling.set_tile_num(tile_num);
  tiling.set_tile_len(tile_len);
  tiling.set_tail_len(tail_len);
  tiling.set_is_double_buffer(is_double_buffer);
  
  context->SetBlockDim(core_used);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(BnTrainingReduce).Tiling(TilingFunc);
}
