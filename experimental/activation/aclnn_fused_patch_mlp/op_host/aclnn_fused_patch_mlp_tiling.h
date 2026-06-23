#ifndef ACLNN_FUSED_PATCH_MLP_TILING_H
#define ACLNN_FUSED_PATCH_MLP_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedPatchMlpTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalN);
  TILING_DATA_FIELD_DEF(uint32_t, inFeatures);
  TILING_DATA_FIELD_DEF(uint32_t, hiddenSize);
  TILING_DATA_FIELD_DEF(uint32_t, numLayers);
  TILING_DATA_FIELD_DEF(uint32_t, tileM);
  TILING_DATA_FIELD_DEF(uint32_t, tileN);
  TILING_DATA_FIELD_DEF(uint32_t, tileK);
  TILING_DATA_FIELD_DEF(uint32_t, firstInDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedPatchMlp, FusedPatchMlpTilingData)

} // namespace optiling

#endif // ACLNN_FUSED_PATCH_MLP_TILING_H
