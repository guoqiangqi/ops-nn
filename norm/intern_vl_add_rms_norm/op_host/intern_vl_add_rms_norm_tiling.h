#ifndef INTERNVL_ADD_RMS_NORM_TILING_H_
#define INTERNVL_ADD_RMS_NORM_TILING_H_

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(InternVlAddRmsNormTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, seq_len);
    TILING_DATA_FIELD_DEF(uint32_t, hidden_size);
    TILING_DATA_FIELD_DEF(uint32_t, tile_size);
    TILING_DATA_FIELD_DEF(uint32_t, tile_num);
    TILING_DATA_FIELD_DEF(uint32_t, dtype_size);
    TILING_DATA_FIELD_DEF(uint64_t, total_size);
    TILING_DATA_FIELD_DEF(float, eps);
    TILING_DATA_FIELD_DEF(uint32_t, block_num);
    TILING_DATA_FIELD_DEF(uint32_t, tokens_per_core);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(InternVlAddRmsNorm, InternVlAddRmsNormTilingData)

} // namespace optiling

#endif
