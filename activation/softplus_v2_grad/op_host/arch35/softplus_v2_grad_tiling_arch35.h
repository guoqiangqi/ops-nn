// SoftplusV2Grad Tiling — arch35 头文件
#pragma once
#include <cstdint>
#include <vector>
#include <exe_graph/runtime/tiling_context.h>
#include "../op_kernel/arch35/softplus_v2_grad_tiling_struct.h"

// ============================================================
// Tiling 函数模块（无状态，与 CANN 框架零耦合）
// 作用域：namespace softplus_v2_grad
// ============================================================

namespace softplus_v2_grad {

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

inline void GetCoreRange(int64_t core_id, int64_t tiles_main, int64_t cores_tail,
    int64_t& start, int64_t& end)
{
    if (core_id < cores_tail) {
        start = core_id * (tiles_main + 1);
        end = start + tiles_main + 1;
    } else {
        start = cores_tail * (tiles_main + 1) + (core_id - cores_tail) * tiles_main;
        end = start + tiles_main;
    }
}

inline int64_t GetUBSplitRange(int64_t a_o_off, int64_t a_o, int64_t a_i, int64_t a_i_tail)
{
    return (a_o_off == a_o - 1) ? a_i_tail : a_i;
}

bool PrecomputeInputStrides(const std::vector<int64_t>& s, std::vector<int64_t>& strides);
bool PrecomputeOutputStrides(const std::vector<int64_t>& s, std::vector<int64_t>& strides);

} // namespace softplus_v2_grad

// ============================================================
// SoftplusV2GradTiling — CANN 主线：单次归一化 → 映射 rank → 模板填充
// ============================================================
namespace optiling {

struct SoftplusV2GradCompileInfo {
    uint64_t coreNum;
    uint64_t ubSize;
};

class SoftplusV2GradTiling {
public:
    explicit SoftplusV2GradTiling(gert::TilingContext* ctx);
    ge::graphStatus RunTiling();

private:
    ge::graphStatus GetShapeInfo();
    template<int64_t R> ge::graphStatus DoTilingAndSet();

    gert::TilingContext* ctx_;
    std::vector<std::vector<int64_t>> raw_input_shapes_;
    std::vector<std::vector<int64_t>> raw_output_shapes_;
    std::vector<int64_t>              max_bro_shape_;
    std::vector<std::vector<int64_t>> normal_input_shapes_;
    std::vector<std::vector<int64_t>> normal_output_shapes_;
    int64_t dtype_size_ = 0;
    int64_t rank_ = 0;
    float beta_ = 1.0f;
    float threshold_ = 20.0f;
};

} // namespace optiling
