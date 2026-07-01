// SoftplusV2Grad TilingData — 按 rank 模板化，体积分两档
#pragma once
#include <cstdint>

// === 算子特定常量 ===
// 2 输入 (gradOutput, self), 1 输出 (gradInput)
constexpr int64_t kMaxInputSlots  = 2;
constexpr int64_t kMaxOutputSlots = 1;
// 物理存活节点 P = 4 (覆盖 fp16/bf16 含 Cast 路径)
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
struct SoftplusV2GradTilingData {
    SplitResult     split;
    MultiCoreResult multicore;
    int64_t         rank;            // 实际 rank (0~8)，Kernel 运行期读取
    int64_t         per_buf_bytes;   // UB/P 向下对齐 32B，Kernel 用此初始化 TBuf
    int64_t         max_bro_shape[kRank];
    int64_t         num_inputs;
    int64_t         num_outputs;
    int64_t         input_shapes [kMaxInputSlots][kRank];
    int64_t         input_strides[kMaxInputSlots][kRank];
    int64_t         output_shapes[kMaxOutputSlots][kRank];
    int64_t         output_strides[kMaxOutputSlots][kRank];
    float           beta;            // 标量属性: softplus 陡峭度 (默认 1.0)
    float           threshold;       // 标量属性: 数值稳定性阈值 (默认 20.0)
};
