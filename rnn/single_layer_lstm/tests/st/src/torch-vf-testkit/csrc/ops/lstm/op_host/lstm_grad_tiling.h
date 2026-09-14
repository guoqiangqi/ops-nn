/**
 * Host-side tiling for the backward -- no gert, same idea as lstm_tiling.h.
 *
 * The decision is the operator's own: LstmGradRegbaseSmallUbLayout::Fill plus the two gates in
 * SingleLayerLstmGradTilingArch35. Only the plumbing differs.
 */

#ifndef NPU_VF_TESTKITS_LSTM_GRAD_TILING_H
#define NPU_VF_TESTKITS_LSTM_GRAD_TILING_H

#include <cstdint>
#include <string>

#include "single_layer_lstm_grad_regbase_tiling_data.h"

namespace npu_vf_testkits {

struct LstmGradTilingResult {
    LstmGradRegbaseSmallTilingData data{};
    uint32_t block_dim = 0;
    /* fp32 ACCUMULATORS FOR dw AND db, IN ELEMENTS. Zero at float, where the outputs already are
     * the accumulators; [4H, I+H] + [4H] at half and bfloat16.
     *
     * The time sum for dw and db is split across time blocks, so each block contributes a partial
     * sum that has to be added in. Adding it at the operator's own width rounds every partial, and
     * the error grows with the block count: measured at T=64 B=2 I=128 H=128, mare reached 11.4 on
     * dw and 14.9 on db at bfloat16 against a limit of 2.0, while the same shape at float32 passed.
     * The paradigm's rule for this part is "fp16 operands, fp32 accumulation"; the library's own
     * general path allocates the same pair of fp32 workspaces for the same reason. The narrowing
     * then happens once, at the end, per column chunk.
     *
     * The caller must hand this buffer ZEROED -- the partial sums are atomic-added into it. */
    int64_t workspace_floats = 0;
    bool ok = false;
    std::string why;
};

/* Plan the backward of one FullLayer.
 *
 * There is no constant ceiling on hidden_size any more -- the kernel walks the hidden axis one
 * vector register at a time and streams w[:, I:I+H] instead of holding it -- so the only thing that
 * refuses a shape here is the measured UB layout. Refusing is the point: the operator would
 * otherwise fall back to a legacy pipeline that has never been verified on this SoC, and this
 * testkit will not launch code it cannot vouch for.
 */
LstmGradTilingResult PlanLstmGradTiling(int64_t time_step, int64_t batch, int64_t input_size, int64_t hidden,
                                        bool has_bias, int64_t elem_bytes);

} // namespace npu_vf_testkits

#endif // NPU_VF_TESTKITS_LSTM_GRAD_TILING_H
