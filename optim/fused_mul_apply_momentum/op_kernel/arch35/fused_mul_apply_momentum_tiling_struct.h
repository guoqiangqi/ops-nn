/**
 * FusedMulApplyMomentum TilingData - templated by rank, volume split into two tiers
 * Location: op_kernel/arch35/fused_mul_apply_momentum_tiling_struct.h
 */
#pragma once
#include <cstdint>

// === Operator-specific constants ===
constexpr int64_t kMaxInputSlots  = 6;   // var, accum, lr, x1, momentum, x2
constexpr int64_t kMaxOutputSlots = 2;   // out_var, out_accum
constexpr int64_t kPhysNodes      = 3;   // Physical survival nodes P (= TBuf slots)

struct SplitResult {
    int64_t axis;       // UB split axis
    int64_t a_i;        // Inner axis tile size (elements)
    int64_t a_o;        // Outer axis tile count
    int64_t a_i_tail;   // Tail block size (elements)
};

struct MultiCoreResult {
    int64_t num_cores;    // Number of participating cores
    int64_t total_tiles;  // Total tile count
    int64_t tiles_main;   // Main tiles per core
    int64_t cores_tail;   // Cores handling one extra tile
};

template<int64_t kRank>
struct FusedMulApplyMomentumTilingData {
    // === Standard split fields ===
    SplitResult     split;            // UB split result (from FindSplitAxis)
    MultiCoreResult multicore;        // Multi-core split result (from MultiCoreSplit)
    int64_t         rank;             // Actual effective rank (after pad & squeeze)
    int64_t         per_buf_bytes;    // Single buffer bytes = (UB/P) & ~31
    int64_t         per_buf_elems;    // Single buffer elements = per_buf_bytes / sizeof(T)
    bool            use_nesterov;     // Nesterov switch (from GE attribute)
    int64_t         max_bro_shape[kRank]; // Broadcast shape per dimension (coordinate system)
    int64_t         num_inputs;       // Input tensor count (= 6)
    int64_t         num_outputs;      // Output tensor count (= 2)
    int64_t         input_shapes[kMaxInputSlots][kRank];  // Input shapes (padded with 1)
    int64_t         input_strides[kMaxInputSlots][kRank]; // Input GM strides (broadcast axis = 0)
    int64_t         output_shapes[kMaxOutputSlots][kRank]; // Output shapes (padded with 1)
    int64_t         output_strides[kMaxOutputSlots][kRank]; // Output GM strides
};
