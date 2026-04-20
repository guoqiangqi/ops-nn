#ifndef BN_TRAINING_REDUCE_TILING_DATA_H
#define BN_TRAINING_REDUCE_TILING_DATA_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(BnTrainingReduceTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, core_num);
  TILING_DATA_FIELD_DEF(uint32_t, channels);
  TILING_DATA_FIELD_DEF(uint32_t, reduceDim);
  TILING_DATA_FIELD_DEF(uint32_t, reduce_tile);
  TILING_DATA_FIELD_DEF(uint32_t, reduce_tile_num);
  TILING_DATA_FIELD_DEF(uint32_t, reduce_tail);
  TILING_DATA_FIELD_DEF(uint32_t, use_double_buffer);
  TILING_DATA_FIELD_DEF(uint32_t, core_data);
  TILING_DATA_FIELD_DEF(uint32_t, core_tail);
  TILING_DATA_FIELD_DEF(uint32_t, tail_chan);
  TILING_DATA_FIELD_DEF(uint32_t, channel_block);
  TILING_DATA_FIELD_DEF(uint32_t, dtype_id);
  TILING_DATA_FIELD_DEF(uint32_t, format_id);
  TILING_DATA_FIELD_DEF(uint32_t, n_dim);
  TILING_DATA_FIELD_DEF(uint32_t, c_dim);
  TILING_DATA_FIELD_DEF(uint32_t, d_dim);
  TILING_DATA_FIELD_DEF(uint32_t, h_dim);
  TILING_DATA_FIELD_DEF(uint32_t, w_dim);
  TILING_DATA_FIELD_DEF(uint32_t, c0_dim);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BnTrainingReduce, BnTrainingReduceTilingData)
}
#endif
