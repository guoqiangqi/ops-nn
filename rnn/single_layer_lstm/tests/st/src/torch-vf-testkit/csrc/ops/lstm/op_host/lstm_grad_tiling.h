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
 *
 * `elem_bytes` IS THE CALLER'S ELEMENT WIDTH, 4 OR 2, AND IT IS AN ARGUMENT RATHER THAN A CONSTANT.
 * Eight of the layout's regions hold dtype-T rows and halve at fp16 / bf16 -- see
 * LstmGradRegbaseSmallUbLayout::Fill, which is the same formula the kernel addresses UB with -- so
 * costing every width at 4 bytes turns away shapes that do fit. Measured over the 500-row backward
 * case table (torch-vf-lstm-backward.csv), on its 333 narrow rows: 98 inside the window when the
 * budget is always computed at 4 bytes, 119 at the true width. No fp32 row moves either way.
 *
 * It is not a bounds question and never was. This struct carries scalars only; the kernel sizes its
 * own UB from sizeof(T) on the device side. A 4 for a 2-byte caller was purely conservative.
 *
 * WHAT 119 IS, AND WHAT IT IS NOT. It is a SHAPE-SIDE count -- how many of the 333 narrow rows this
 * function hands to path S -- and it is the whole of what the narrow-dtype work buys in REACH. The
 * 333 partition, from the shape-side survey of that case table:
 *
 *     130  refused by `hidden > 64`
 *      76  refused by the UB budget this header exists to cost correctly
 *       8  degenerate rows
 *     119  dispatched
 *     ---
 *     333
 *
 * Two of those are recountable from the table alone and were: it has 167 fp32 / 167 fp16 / 166
 * bf16 rows, so 333 narrow, and its case names carry H, of which 130 narrow rows have H > 64. The
 * survey's model was calibrated against ground truth on the fp32 leg -- it predicted 47 runnable
 * rows there and 45 ran -- so read the dispatched figure as 119 +/- 2.
 *
 * ONE LINE OF THAT PARTITION IS NOT SETTLED, AND IT IS THE `8`. The table holds TWELVE zero-dim
 * narrow rows, not eight -- three families of four (`T3_B0_I33_H17`, `T3_B5_I0_H17`,
 * `T3_B5_I33_H0`). The plugin answers `B == 0` and `H == 0` early, which is exactly the eight; the
 * four `I == 0` rows are therefore counted somewhere else, and the arithmetic only closes if they
 * sit inside the 76. That is the likely reading and it leaves 119 standing. The other reading --
 * degenerate is 12 and dispatched 115 -- is outside the +/- 2 above. Distinguishing them needs a
 * replay of this function over the table, which has not been run; until it is, treat 119 as
 * 119/115 and do not quote the +/- 2 as if it covered this. The rest of the partition recounts
 * exactly, which is why this one line is called out rather than smoothed over.
 *
 * DO NOT IMPORT THE PRECISION-SIDE COUNTS HERE. Figures near 298 / 289 have been quoted for this
 * change; they come from an accuracy survey driven on a synthetic leg that never launched a kernel,
 * and they answer "how many rows compare green", not "how many rows can be dispatched at all",
 * which is the only question this window decides. The two are not comparable and neither bounds the
 * other.
 */
LstmGradTilingResult PlanLstmGradTiling(int64_t time_step, int64_t batch, int64_t input_size, int64_t hidden,
                                        bool has_bias, int64_t elem_bytes);

} // namespace npu_vf_testkits

#endif // NPU_VF_TESTKITS_LSTM_GRAD_TILING_H
