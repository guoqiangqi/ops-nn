// soft_margin_loss_grad TilingData — 按 rank 模板化
#pragma once
#include <cstdint>

constexpr int64_t kMaxInputSlots  = 3;
constexpr int64_t kMaxOutputSlots = 1;
constexpr int64_t kPhysNodes      = 4;

struct SplitResult {
    int64_t axis;
    int64_t a_i;
    int64_t a_o;
    int64_t a_i_tail;
};

struct MultiCoreResult {
    int64_t num_cores;
    int64_t total_tiles;
    int64_t tiles_main;
    int64_t cores_tail;
};

template<int64_t kRank>
struct SoftMarginLossGradTilingData {
    SplitResult     split;
    MultiCoreResult multicore;
    int64_t         rank;
    int64_t         per_buf_bytes;
    int64_t         max_bro_shape[kRank];
    int64_t         num_inputs;
    int64_t         num_outputs;
    int64_t         input_shapes[kMaxInputSlots][kRank];
    int64_t         input_strides[kMaxInputSlots][kRank];
    int64_t         output_shapes[kMaxOutputSlots][kRank];
    int64_t         output_strides[kMaxOutputSlots][kRank];
    int64_t         reduction;
    float           cof;       // mean→1/numel, none/sum→1（按 attr 计算；attr 缺失时为 mean 兜底）
    int64_t         total_elems;  // out numel，供 kernel 在 attr 缺失时按 GM reduction 重算 cof
};
