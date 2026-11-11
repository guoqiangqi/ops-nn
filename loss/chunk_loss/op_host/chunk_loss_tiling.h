#ifndef CHUNKLOSS_TILING_H_
#define CHUNKLOSS_TILING_H_

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(ChunkLossTilingData)
TILING_DATA_FIELD_DEF(uint32_t, m);
TILING_DATA_FIELD_DEF(uint32_t, h);
TILING_DATA_FIELD_DEF(uint32_t, v);
TILING_DATA_FIELD_DEF(uint32_t, aicNum);
TILING_DATA_FIELD_DEF(float, alpha);
TILING_DATA_FIELD_DEF(int64_t, ignoreIndex);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ChunkLoss, ChunkLossTilingData)

struct ChunkLossCompileInfo {
    uint32_t aicNum = 0;
    int64_t sysWorkspaceSize = 0;
};
} // namespace optiling

#endif
