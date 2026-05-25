#ifndef INTERNVL_ADD_RMS_NORM_KERNEL_TILING_H_
#define INTERNVL_ADD_RMS_NORM_KERNEL_TILING_H_

#include <stdint.h>

namespace optiling {

struct InternVlAddRmsNormTilingData {
    uint32_t batch;
    uint32_t seq_len;
    uint32_t hidden_size;
    uint32_t tile_size;
    uint32_t tile_num;
    uint32_t dtype_size;
    uint64_t total_size;
    float eps;
    uint32_t block_num;
    uint32_t tokens_per_core;
};

} // namespace optiling

#endif
