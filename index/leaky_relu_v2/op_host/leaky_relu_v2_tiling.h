#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(LeakyReluV2TilingData)
TILING_DATA_FIELD_DEF(uint32_t, elementsPerCore);
TILING_DATA_FIELD_DEF(uint32_t, tileSize);
TILING_DATA_FIELD_DEF(uint32_t, innerLoops);
TILING_DATA_FIELD_DEF(float, alpha);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(LeakyReluV2, LeakyReluV2TilingData)
} // namespace optiling
