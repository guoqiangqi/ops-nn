/**
 * SoftmaxGrad tiling data struct (host/kernel shared), extracted from softmax_grad.h
 */
#ifndef SOFTMAX_GRAD_TILING_DATA_H
#define SOFTMAX_GRAD_TILING_DATA_H

#pragma once
#include "tiling/tiling_data.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SoftmaxGradTilingData)
  TILING_DATA_FIELD_DEF(uint64_t, batchSize);
  TILING_DATA_FIELD_DEF(uint64_t, lastDimSize);
  TILING_DATA_FIELD_DEF(uint32_t, needCoreNum);
  TILING_DATA_FIELD_DEF(uint32_t, tileSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SoftmaxGrad, SoftmaxGradTilingData)
}  // namespace optiling


#endif // SOFTMAX_GRAD_TILING_DATA_H
