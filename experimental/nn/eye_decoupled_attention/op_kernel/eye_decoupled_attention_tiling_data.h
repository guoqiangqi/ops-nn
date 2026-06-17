#ifndef EYE_DECOUPLED_ATTENTION_TILING_DATA_H
#define EYE_DECOUPLED_ATTENTION_TILING_DATA_H
#include <cstdint>
struct EyeDecoupledAttentionTilingData {
    uint32_t B; uint32_t N; uint32_t C; uint32_t hb; uint32_t wb;
    uint32_t bn_h; uint32_t bn_w; uint32_t tile_n; uint32_t totalLength; uint32_t workspaceSize;
};
#endif
