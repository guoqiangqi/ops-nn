// FusedMulApplyKerasMomentum Tiling — arch35 头文件
// 参考源码：adam_apply_one_assign_tiling_arch35.h
#pragma once
#include <cstdint>
#include <vector>
#include <exe_graph/runtime/tiling_context.h>
#include "../../op_kernel/arch35/fused_mul_apply_keras_momentum_tiling_struct.h"

// ============================================================
// Tiling 函数模块（无状态，与 CANN 框架零耦合）
// 作用域：namespace fused_mul_apply_keras_momentum
// ============================================================
namespace fused_mul_apply_keras_momentum {

bool CheckBroadcastShape(
    const std::vector<std::vector<int64_t>>& padded_in,
    const std::vector<std::vector<int64_t>>& padded_out,
    int64_t max_rank);

bool PadAndSqueeze(
    const std::vector<std::vector<int64_t>>& input_shapes,
    const std::vector<std::vector<int64_t>>& output_shapes,
    std::vector<int64_t>&                    maximum_bro_shape,
    std::vector<std::vector<int64_t>>&       normal_input_shapes,
    std::vector<std::vector<int64_t>>&       normal_output_shapes);

bool FindSplitAxis(
    const std::vector<int64_t>& max_bro_shape,
    int64_t dtype_size, int64_t ub_per_core, int64_t phys_nodes,
    SplitResult& out);

bool MultiCoreSplit(
    const std::vector<int64_t>& max_bro_shape,
    const SplitResult& ub_split, int64_t max_cores,
    MultiCoreResult& out);

bool PrecomputeStrides(const std::vector<int64_t>& s, std::vector<int64_t>& strides);

} // namespace fused_mul_apply_keras_momentum

// ============================================================
// FusedMulApplyKerasMomentumTiling — CANN 主线
// ============================================================
namespace optiling {

struct FusedMulApplyKerasMomentumCompileInfo {
    uint64_t coreNum;
    uint64_t ubSize;
};

class FusedMulApplyKerasMomentumTiling {
public:
    explicit FusedMulApplyKerasMomentumTiling(gert::TilingContext* ctx);
    ge::graphStatus RunTiling();

private:
    ge::graphStatus GetShapeInfo();
    template<int64_t R> ge::graphStatus DoTilingAndSet();

    gert::TilingContext* ctx_;
    std::vector<std::vector<int64_t>> raw_input_shapes_;   // 仅张量输入 var/accum/x1
    std::vector<std::vector<int64_t>> raw_output_shapes_;  // var/accum
    std::vector<int64_t>              max_bro_shape_;
    std::vector<std::vector<int64_t>> normal_input_shapes_;
    std::vector<std::vector<int64_t>> normal_output_shapes_;
    int64_t dtype_size_   = 0;
    int64_t rank_         = 0;
    int64_t use_nesterov_ = 0;
};

} // namespace optiling
