#ifndef SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_TILING_DATA_H
#define SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_TILING_DATA_H

#if defined(__CCE_AICORE__)
// Device-side tiling data is provided by the auto-generated kernel_meta header.
#else
#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(SigmoidCrossEntropyWithLogitsGradV2TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);
  TILING_DATA_FIELD_DEF(uint32_t, tileLength);
  TILING_DATA_FIELD_DEF(float, globalScale);
  TILING_DATA_FIELD_DEF(uint8_t, has_weight);
  TILING_DATA_FIELD_DEF(uint8_t, has_pos_weight);
  TILING_DATA_FIELD_DEF(uint8_t, bcast_mode_pos);
  TILING_DATA_FIELD_DEF(uint8_t, bcast_mode_weight);
  TILING_DATA_FIELD_DEF(uint32_t, bcast_vec_len_pos);
  TILING_DATA_FIELD_DEF(uint32_t, bcast_vec_len_weight);
  TILING_DATA_FIELD_DEF(uint32_t, dtype_enum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SigmoidCrossEntropyWithLogitsGradV2, SigmoidCrossEntropyWithLogitsGradV2TilingData)

} // namespace optiling
#endif

#endif // SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_TILING_DATA_H
