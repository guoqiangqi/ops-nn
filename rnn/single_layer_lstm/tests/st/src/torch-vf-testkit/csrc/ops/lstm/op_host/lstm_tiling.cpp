/**
 * See lstm_tiling.h. Every guard and every offset below is the same one
 * SingleLayerLstmTilingFunc applies; keep them in step if that file changes.
 */

#include "lstm_tiling.h"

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
                                uint32_t seq_len_max, uint32_t in_bytes)
{
    if (time_step == 0 || batch == 0 || input_size == 0 || hidden == 0) {
        return Refuse("T, B, input_size and hidden_size must all be positive");
    }
    if (in_bytes != 4 && in_bytes != 2) {
        return Refuse("in_bytes must be 4 (fp32) or 2 (fp16 / bf16); got " + std::to_string(in_bytes));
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

    const uint32_t rows_per_block = SingleLayerLstmFwd::PickRowsPerBlock(batch, SingleLayerLstmBudget::MAX_CLUSTERS);
    if (rows_per_block == 0) {
        return Refuse("no rows-per-cluster split for batch " + std::to_string(batch));
    }

    if (!SingleLayerLstmBudget::RecurrenceFits(batch, hidden, time_step, rows_per_block, in_bytes)) {
        return Refuse("the persistent recurrence does not fit on chip at hidden_size " + std::to_string(hidden));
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
    r.data.timeStep = time_step;
    r.data.seqLenMax = (seq_len_max == 0 || seq_len_max > time_step) ? time_step : seq_len_max;
    r.data.rowsPerBlock = rows_per_block;
    r.data.blockDim = SingleLayerLstmCube::CeilDiv(batch, rows_per_block);
    r.data.tChunk = t_chunk;
    r.data.kChunk = k_chunk;
    r.data.projNChunk = proj_n_chunk;

    /* Workspace in fp32 elements. hAll and cAll carry slot 0 = init_h / init_c so a backward can
     * take h_prev / c_prev as [:-1] and h / c as [1:] without copying. */
    const uint32_t gates = SingleLayerLstmBudget::GATES;
    uint32_t offset = 0;
    r.data.offIgates = offset;
    offset += time_step * batch * gates * hidden;
    r.data.offHAll = offset;
    offset += (time_step + 1) * batch * hidden;
    r.data.offCAll = offset;
    offset += (time_step + 1) * batch * hidden;
    r.data.offStore = offset;
    offset += time_step * batch * gates * hidden;
    /* The fp32 images of x and of the fused weight -- zero elements at fp32. Same helpers the
     * operator's own tiling calls, so the two cannot allocate differently. */
    r.data.offXF32 = offset;
    offset += static_cast<uint32_t>(SingleLayerLstmBudget::ProjInputImageFloats(time_step, batch, input_size, in_bytes));
    r.data.offWF32 = offset;
    offset += static_cast<uint32_t>(SingleLayerLstmBudget::WeightImageFloats(input_size, hidden, in_bytes));

    r.workspace_floats = offset;
    r.ok = true;
    return r;
}

} // namespace npu_vf_testkits
