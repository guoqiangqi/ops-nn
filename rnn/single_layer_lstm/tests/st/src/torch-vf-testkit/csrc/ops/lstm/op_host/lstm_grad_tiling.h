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
    bool ok = false;
    std::string why;
};

/* Plan the backward of one FullLayer.
 *
 * Path S's window is much tighter than the forward's. `hidden > 64` is refused outright ("one
 * vector register row per gate" -- 256 bytes / 4 = 64 fp32), and past that the UB layout is measured
 * and refused if it does not fit, which at fp32 puts the real ceiling near H <= 32 with T*B <= 63.
 * Refusing is the point: the operator would fall back to a legacy pipeline that has never been
 * verified on this SoC, and this testkit will not launch code it cannot vouch for.
 */
LstmGradTilingResult PlanLstmGradTiling(int64_t time_step, int64_t batch, int64_t input_size, int64_t hidden,
                                        bool has_bias);

} // namespace npu_vf_testkits

#endif // NPU_VF_TESTKITS_LSTM_GRAD_TILING_H
