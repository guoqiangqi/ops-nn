#ifndef BN_TRAINING_REDUCE_TILING_DATA_H
#define BN_TRAINING_REDUCE_TILING_DATA_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(BnTrainingReduceTiling)
  TILING_DATA_FIELD_DEF(uint32_t, coreNum)
  TILING_DATA_FIELD_DEF(uint32_t, channels)
  TILING_DATA_FIELD_DEF(uint32_t, reduceDim)
  TILING_DATA_FIELD_DEF(uint32_t, dtype)
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BnTrainingReduce, BnTrainingReduceTiling)
}
#endif
