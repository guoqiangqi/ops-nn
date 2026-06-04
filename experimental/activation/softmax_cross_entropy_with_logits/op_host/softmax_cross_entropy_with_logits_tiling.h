/**
 * @file softmax_cross_entropy_with_logits_tiling.h
 * @brief Tiling data structure for SoftmaxCrossEntropyWithLogits
 * @copyright Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_TILING_H
#define SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SoftmaxCrossEntropyWithLogitsTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, batchSize);
  TILING_DATA_FIELD_DEF(uint32_t, numClasses);
  TILING_DATA_FIELD_DEF(uint32_t, blockBatchLen);
  TILING_DATA_FIELD_DEF(uint32_t, dtypeSize);
  TILING_DATA_FIELD_DEF(uint32_t, tileLen);
  TILING_DATA_FIELD_DEF(uint32_t, needTile);
  TILING_DATA_FIELD_DEF(uint32_t, isNCHW);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SoftmaxCrossEntropyWithLogits, SoftmaxCrossEntropyWithLogitsTilingData)
} // namespace optiling

#endif // SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_TILING_H
