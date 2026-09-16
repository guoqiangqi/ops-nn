/**
 * See lstm_tiling.h. Every guard and every offset below is the same one
 * SingleLayerLstmTilingFunc applies; keep them in step if that file changes.
 */

#include "lstm_tiling.h"
#include <cstdint>

#include "single_layer_lstm_budget.h" // also pulls single_layer_lstm_layout.h -> onchip_budget.h

namespace npu_vf_testkits {

namespace {

LstmTilingResult Refuse(const std::string &why)
{
    LstmTilingResult r;
    r.ok = false;
    r.why = why;
    return r;
}

} // namespace

LstmTilingResult PlanLstmTiling(uint32_t time_step, uint32_t batch, uint32_t input_size, uint32_t hidden,
                                uint32_t seq_len_max, uint32_t in_bytes,
                                uint32_t logical_input_size, uint32_t logical_hidden)
{
    if (time_step == 0 || batch == 0 || input_size == 0 || hidden == 0) {
        return Refuse("T, B, input_size and hidden_size must all be positive");
    }
    if (in_bytes != 4 && in_bytes != 2) {
        return Refuse("in_bytes must be 4 (fp32) or 2 (fp16 / bf16); got " + std::to_string(in_bytes));
    }
    if (logical_input_size > input_size || logical_hidden == 0 || logical_hidden > hidden) {
        return Refuse("logical input/hidden extents must fit their storage extents, with positive logical hidden");
    }
    // Widen-before-compute uses the same 8-element alignment at every storage dtype.
    // Use uint64 here so even rejected uint32 boundary inputs cannot wrap the rounding.
    constexpr uint64_t align = SingleLayerLstmFwd::C0F;
    const uint64_t input_padded = logical_input_size == 0 ? align :
        ((static_cast<uint64_t>(logical_input_size) + align - 1) / align) * align;
    const uint64_t hidden_padded = ((static_cast<uint64_t>(logical_hidden) + align - 1) / align) * align;
    if (input_padded != input_size || hidden_padded != hidden) {
        return Refuse("storage input/hidden extents must equal the 8-element ceiling of logical extents "
                      "(empty logical input uses one storage block)");
    }

    /* The fractal width is a hardware constant, not a tunable: the kernel does no internal padding,
     * so an unaligned shape is refused rather than rounded. THE TWO EXTENTS USE DIFFERENT WIDTHS.
     * input_size is phase A's K axis, and phase A is the only place the caller's dtype reaches the
     * cube -- C0 is 32 BYTES, so it is 8 elements at fp32 and 16 at fp16 and bf16. hidden_size is
     * bounded by the fp32 fractal at every dtype, because phase B and the whole epilogue are fp32
     * whatever the caller sent. */
    if (input_size % SingleLayerLstmFwd::C0F != 0) {
        return Refuse("input_size must be a multiple of " + std::to_string(SingleLayerLstmFwd::C0F) +
                      " at every dtype; got " + std::to_string(input_size));
    }
    if (hidden % SingleLayerLstmFwd::C0F != 0) {
        return Refuse("hidden_size must be a multiple of " + std::to_string(SingleLayerLstmFwd::C0F) + "; got " +
                      std::to_string(hidden));
    }

    /* The rows one cluster holds ON CHIP, not the rows it owns: the grid strides over the batch by
     * blockDim * rows_per_block. Mirrors SingleLayerLstmTilingFunc. Zero means not even one row
     * fits, and the two tests below then report which of them failed at one row. */
    uint32_t rows_per_block =
        SingleLayerLstmBudget::PickRowChunk(batch, hidden, time_step, input_size, in_bytes);
    if (rows_per_block == 0) {
        rows_per_block = 1;
    }

    if (!SingleLayerLstmBudget::RecurrenceFits(batch, hidden, time_step, rows_per_block, in_bytes)) {
        return Refuse("the persistent recurrence does not fit on chip at hidden_size " + std::to_string(hidden) +
                      ", even with one batch row on chip");
    }

    uint32_t t_chunk = 0;
    uint32_t k_chunk = 0;
    uint32_t proj_n_chunk = 0;
    if (!SingleLayerLstmBudget::PickProjTiling(rows_per_block, input_size, hidden, time_step, in_bytes, &t_chunk,
                                              &k_chunk, &proj_n_chunk)) {
        return Refuse("the input projection does not fit on chip at (T=" + std::to_string(time_step) +
                      ", B=" + std::to_string(batch) + ", I=" + std::to_string(input_size) +
                      ", H=" + std::to_string(hidden) + ") with " + std::to_string(in_bytes) + "-byte elements");
    }

    LstmTilingResult r;
    r.data.batch = batch;
    r.data.inputSize = input_size;
    r.data.hiddenSize = hidden;
    r.data.logicalInputSize = logical_input_size;
    r.data.logicalHiddenSize = logical_hidden;
    r.data.timeStep = time_step;
    r.data.seqLenMax = (seq_len_max == 0 || seq_len_max > time_step) ? time_step : seq_len_max;
    r.data.rowsPerBlock = rows_per_block;
    r.data.blockDim = SingleLayerLstmCube::CeilDiv(batch, rows_per_block);
    if (r.data.blockDim > SingleLayerLstmBudget::MAX_CLUSTERS) {
        r.data.blockDim = SingleLayerLstmBudget::MAX_CLUSTERS;
    }
    r.data.tChunk = t_chunk;
    r.data.kChunk = k_chunk;
    r.data.projNChunk = proj_n_chunk;
    /* Phase A on the vector units where the cube is both wasteful and imprecise; inert otherwise.
     * The same function the operator's own tiling calls, so both hosts pick the same path. */
    uint32_t proj_vec_ktile = 0;
    r.data.projVec = SingleLayerLstmBudget::PickVecProj(rows_per_block, batch, input_size, hidden, time_step,
                                                        &proj_vec_ktile) ? 1U : 0U;
    r.data.projVecKTile = proj_vec_ktile;

    /* Workspace in fp32 elements. hAll and cAll carry slot 0 = init_h / init_c so a backward can
     * take h_prev / c_prev as [:-1] and h / c as [1:] without copying. */
    /* uint64 AND CHECKED, BECAUSE THE FIELDS ARE uint32 -- mirrors SingleLayerLstmTilingFunc.
     * T*B*4H alone passes 4 G at T=4, B=16384, H=4096, a shape this operator now accepts; in uint32
     * the running total wraps and every later offset points inside another buffer. */
    const uint64_t gates = SingleLayerLstmBudget::GATES;
    uint64_t offset = 0;
    const uint64_t ig_elems = static_cast<uint64_t>(time_step) * batch * gates * hidden;
    const uint64_t hc_elems = static_cast<uint64_t>(time_step + 1) * batch * hidden;
    r.data.offIgates = static_cast<uint32_t>(offset);
    offset += ig_elems;
    r.data.offHAll = static_cast<uint32_t>(offset);
    offset += hc_elems;
    r.data.offCAll = static_cast<uint32_t>(offset);
    offset += hc_elems;
    r.data.offStore = static_cast<uint32_t>(offset);
    offset += ig_elems;
    /* The fp32 image of the fused weight -- zero elements at fp32. Same helper the operator's own
     * tiling calls, so the two cannot allocate differently. x has no image: it is fp32 at every
     * operator width, so the cube reads the caller's tensor directly. */
    r.data.offXF32 = static_cast<uint32_t>(offset); // retained, always zero-length
    r.data.offWF32 = static_cast<uint32_t>(offset);
    offset += SingleLayerLstmBudget::WeightImageFloats(input_size, hidden, in_bytes);
    r.data.offHRepair = static_cast<uint32_t>(offset);
    offset += SingleLayerLstmBudget::OverflowRepairPlaneFloats(batch, hidden, in_bytes);
    r.data.offHRepairValid = static_cast<uint32_t>(offset);
    offset += SingleLayerLstmBudget::OverflowRepairPlaneFloats(batch, hidden, in_bytes);
    r.data.offOverflowGuard = static_cast<uint32_t>(offset);
    offset += SingleLayerLstmBudget::OverflowGuardFloats(in_bytes);
    if (offset > static_cast<uint64_t>(UINT32_MAX)) {
        return Refuse("the workspace this shape needs is " + std::to_string(offset) +
                      " fp32 elements, past what a uint32 offset field can address");
    }

    r.workspace_floats = offset;
    r.ok = true;
    return r;
}

} // namespace npu_vf_testkits
