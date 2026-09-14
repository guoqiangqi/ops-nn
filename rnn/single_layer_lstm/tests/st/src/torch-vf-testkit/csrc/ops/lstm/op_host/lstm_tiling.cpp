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
    const uint32_t c0_in = SingleLayerLstmCube::C0_BYTES / in_bytes;
    if (input_size % c0_in != 0) {
        return Refuse("input_size must be a multiple of " + std::to_string(c0_in) + " at " +
                      std::to_string(in_bytes) + "-byte elements; got " + std::to_string(input_size));
    }
    if (hidden % SingleLayerLstmFwd::C0F != 0) {
        return Refuse("hidden_size must be a multiple of " + std::to_string(SingleLayerLstmFwd::C0F) + "; got " +
                      std::to_string(hidden));
    }

    /* An UPPER BOUND, not a divisor: the last cluster may own fewer rows and sizes every extent from
     * its own count (SingleLayerLstmFwd::RowsOfBlock). Requiring exact division put the whole batch on
     * one cluster at B = 4097 and refused the shape. */
    const uint32_t rows_per_block = SingleLayerLstmFwd::PickRowsPerBlock(batch, SingleLayerLstmBudget::MAX_CLUSTERS);
    if (rows_per_block == 0) {
        return Refuse("no rows-per-cluster for batch " + std::to_string(batch));
    }

    /* T == 1 FIRST, AND IT IS NOT A FALLBACK -- same order, and for the same reason, as
     * SingleLayerLstmTilingFunc: at one timestep the operator is one [B, I+H] x [I+H, 4H] GEMM and
     * the recurrence's resident W_hh^T is not needed at all. If the fused operands do not fit (its
     * K axis is the wider one), the persistent path is still tried below. */
    uint32_t t_chunk = 0;
    uint32_t k_chunk = 0;
    uint32_t fused = 0;
    uint32_t rows_per_stripe = 0;
    /* `hidden` rather than 0, so that the value is the full gate width on EVERY path that never
     * reaches the fused search -- the persistent one below, and a refusal. The kernel divides by it
     * (SingleLayerLstmFwd::NumNChunks), so a zero here is not a wider pass, it is a trap. */
    uint32_t n_wide = hidden;
    uint32_t a_stream = 0;
    /* The CUBE's pass width on the persistent path -- a second axis from `n_wide`, which cuts the
     * epilogue. `hidden` rather than 0 for the same reason: the kernel divides by it. */
    uint32_t n_cube = hidden;
    if (time_step == 1) {
        /* BOTH OUT-PARAMETERS ARE PASSED, AND THAT IS NOT OPTIONAL HERE. PickFusedRowStripe refuses
         * outright rather than hand back an N-blocked tiling to a caller that cannot receive the
         * width -- so omitting them would silently keep every hidden_size > 1024 shape refused in
         * the testkit while the operator ran it. The census goes through THIS file. */
        rows_per_stripe = SingleLayerLstmBudget::PickFusedRowStripe(batch, rows_per_block, input_size, hidden,
                                                                    in_bytes, &k_chunk, &n_wide, &a_stream);
        if (rows_per_stripe != 0) {
            t_chunk = 1;
            fused = 1;
        }
    }
    /* ONE CALL FOR BOTH PHASES. The stripe is the M scale of the projection and of the recurrence
     * alike, so picking it against only one of them would accept a shape the other cannot hold. */
    if (rows_per_stripe == 0) {
        /* `&n_cube` IS NOT OPTIONAL -- PickRowStripe's second pass refuses rather than hand an
         * N-blocked tiling to a caller that cannot receive the width, so omitting it would keep every
         * hidden_size > 1024 shape at T > 1 refused in the testkit while the operator ran it. The
         * census goes through THIS file. */
        rows_per_stripe = SingleLayerLstmBudget::PickRowStripe(batch, rows_per_block, input_size, hidden, time_step,
                                                              in_bytes, &t_chunk, &k_chunk, &n_cube);
    }
    if (rows_per_stripe == 0) {
        return Refuse("no row stripe fits on chip at (T=" + std::to_string(time_step) + ", B=" +
                      std::to_string(batch) + ", I=" + std::to_string(input_size) + ", H=" +
                      std::to_string(hidden) + ") with " + std::to_string(in_bytes) + "-byte elements");
    }
    /* The persistent path does not block N and does not stream the A tile: only the fused search
     * sets these, and a shape that fell through to PickRowStripe must carry the full-width, resident
     * arrangement whatever the fused attempt left in the locals. Resetting here rather than at the
     * call site keeps the two arms from sharing a variable's history. */
    if (fused == 0) {
        n_wide = hidden;
        a_stream = 0;
    } else {
        n_cube = hidden; // the fused path runs no recurrence; its cube width is `n_wide`
    }

    LstmTilingResult r;
    r.data.batch = batch;
    r.data.inputSize = input_size;
    r.data.hiddenSize = hidden;
    r.data.timeStep = time_step;
    r.data.seqLenMax = (seq_len_max == 0 || seq_len_max > time_step) ? time_step : seq_len_max;
    r.data.rowsPerBlock = rows_per_block;
    r.data.blockDim = SingleLayerLstmCube::CeilDiv(batch, rows_per_block);
    r.data.rowsPerStripe = rows_per_stripe;
    r.data.tChunk = t_chunk;
    r.data.kChunk = k_chunk;
    r.data.fused = fused;
    r.data.nWide = n_wide;
    r.data.aStream = a_stream;
    r.data.nCube = n_cube;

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
    /* The widened W_hh^T, on the one combination that reads it: a streamed recurrence at a narrow
     * dtype. Same predicate, same Layout, same order as SingleLayerLstmTilingFunc -- see the note
     * there. */
    if (fused == 0 && in_bytes != sizeof(float)) {
        const SingleLayerLstmFwd::Layout recur(batch, hidden, time_step, rows_per_stripe, in_bytes, 0, n_cube);
        if (recur.stream != 0) {
            r.data.offWhf = offset;
            offset += gates * hidden * hidden;
        }
    }

    r.workspace_floats = offset;
    r.ok = true;
    return r;
}

} // namespace npu_vf_testkits
