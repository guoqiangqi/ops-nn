#ifndef BN_TRAINING_REDUCE_TILING_DATA_H
#define BN_TRAINING_REDUCE_TILING_DATA_H

struct BnTrainingReduceTilingData {
    uint32_t core_num;
    uint32_t channels;
    uint32_t reduceDim;
    uint32_t batch;
    uint32_t inner_size;
    uint32_t core_data;
    uint32_t core_tail;
    uint32_t tail_chan;
    uint32_t tile_num;
    uint32_t tile_len;
    uint32_t tail_len;
    uint32_t is_double_buffer;
};

#endif
