#ifndef SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_TILING_DATA_H
#define SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_TILING_DATA_H

#if defined(__CCE_AICORE__)
// Device-side tiling data is provided by the auto-generated kernel_meta header.
#else
#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(SigmoidCrossEntropyWithLogitsGradV2TilingData)
  TILING_DATA_FIELD_DEF(uint64_t, smallCoreDataNum);
  TILING_DATA_FIELD_DEF(uint64_t, bigCoreDataNum);
  TILING_DATA_FIELD_DEF(uint64_t, finalBigTileNum);
  TILING_DATA_FIELD_DEF(uint64_t, finalSmallTileNum);
  TILING_DATA_FIELD_DEF(uint64_t, tileDataNum);
  TILING_DATA_FIELD_DEF(uint64_t, smallTailDataNum);
  TILING_DATA_FIELD_DEF(uint64_t, bigTailDataNum);
  TILING_DATA_FIELD_DEF(uint64_t, tailBlockNum);
  TILING_DATA_FIELD_DEF(float, globalScale);
  TILING_DATA_FIELD_DEF(uint32_t, has_weight);
  TILING_DATA_FIELD_DEF(uint32_t, has_pos_weight);
  TILING_DATA_FIELD_DEF(uint32_t, dtype_enum);
  TILING_DATA_FIELD_DEF(uint32_t, fp32_lite_mode);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SigmoidCrossEntropyWithLogitsGradV2, SigmoidCrossEntropyWithLogitsGradV2TilingData)

} // namespace optiling
#endif

#endif // SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_TILING_DATA_H
