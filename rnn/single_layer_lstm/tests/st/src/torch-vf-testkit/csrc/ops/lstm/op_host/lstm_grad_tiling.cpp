/**
 * See lstm_grad_tiling.h. Every constant and every gate below is taken from
 * single_layer_lstm_grad_tiling_arch35.cpp:33-37, :141, :200-215; keep them in step if that changes.
 */

#include "lstm_grad_tiling.h"

#include <cstdlib>

/* Only the tiling-data header, never single_layer_lstm_grad_regbase_small.h -- that one pulls in
 * kernel_operator.h, which is bisheng's. LstmGradRegbaseSmallUbLayout and CeilDivI64 both live here,
 * and this header includes nothing but <cstdint>. */
#include "onchip_budget.h" // CAP_UB -- the forward's copy of the same number

namespace npu_vf_testkits {

namespace {

constexpr int64_t kChunkCols = 64;
constexpr int64_t kMBlock = 64;
constexpr int64_t kMaxCores = 16;
constexpr int64_t kUbReserve = 16 * 1024; // TPipe meta + safety margin
constexpr int64_t kFp32Bytes = 4;

/* UB size. The operator reads it from the platform; the forward's onchip_budget.h hardcodes the same
 * number for the same SoC (CAP_UB = 248 KB), and all 34 Ascend950*.ini on the box report
 * ub_size=253952 without exception. Using the shared constant keeps one source of truth. */
constexpr int64_t kUbBytes = static_cast<int64_t>(SingleLayerLstmCube::CAP_UB);

LstmGradTilingResult Refuse(const std::string &why)
{
    LstmGradTilingResult r;
    r.ok = false;
    r.why = why;
    return r;
}

} // namespace

LstmGradTilingResult PlanLstmGradTiling(int64_t time_step, int64_t batch, int64_t input_size, int64_t hidden,
                                        bool has_bias, int64_t elem_bytes)
{
    if (time_step <= 0 || batch <= 0 || input_size <= 0 || hidden <= 0) {
        return Refuse("T, B, input_size and hidden_size must all be positive");
    }
    /* NO CEILING ON hidden_size HERE ANY MORE, AND BOTH REASONS FOR ONE ARE GONE.
     *
     * The register blocking went first: every loop in the kernel that walks the hidden axis now
     * steps one vector register at a time (VL_F32) and calls UpdateMask once per step, so a row
     * wider than a register is several steps rather than a read past the end.
     *
     * The UB plan went second: w[:, I:I+H] used to be resident, which is O(hidden_size^2) and no
     * amount of chunking elsewhere could pay for it; it is now streamed through the same
     * [4H, chunkCols] buffer the input columns use. What remains scaling with hidden_size is
     * accounted for below, and a shape that does not fit is refused there, by measured bytes
     * rather than by a constant. */

    const int64_t budget = kUbBytes - kUbReserve;

    /* THE TIME BLOCK IS SEARCHED DOWN FROM THE WHOLE SEQUENCE, and the search is what replaced the
     * old `hidden > 64` and `does not fit in UB` refusals.
     *
     * What scales with time in the UB plan is the eight resident planes and dgate; nothing else
     * does. So the largest block that fits is the answer, and a sequence of any length is then
     * ceil(T / tBlock) passes. Searching downward rather than solving for it keeps this honest
     * about the plan's alignment padding -- Fill is the only thing that knows the region rounding,
     * and this asks it rather than reproducing it.
     *
     * THE ELEMENT WIDTH REACHES THE PLAN TOO: LstmGradRegbaseSmall<T> calls Fill with sizeof(T),
     * so a host that always passed 4 would size for fp32 and the half kernel would read a layout
     * it did not lay out.
     *
     * One timestep is the floor. If a single step does not fit, no blocking can help and the shape
     * is genuinely outside this path -- that refusal is real and names the one-step figure. */
    /* THREE KNOBS, AND THEY RELIEVE DIFFERENT REGIONS. The plan has a row-scaled part (the seven
     * saved planes, dy and dgate, all [tBlock*bBlock, H]), a batch-scaled part (the staged initial
     * state and the ping-pong) and a column-scaled part (wChunk, dwAcc and outStage, all
     * 4H x chunkCols). `tBlock` and `bBlock` both cut rows but only `bBlock` cuts the second group,
     * and `chunkCols` is the only lever on the third. Searching all four is what lets a shape use
     * whichever slack it actually has. Measured over the 482 non-empty backward cases: column
     * chunking with time blocking alone covers 404, adding batch blocking covers all 482, adding
     * gate blocking instead of batch blocking covers 408. Gate blocking adds nothing ON THAT SET
     * -- it is what extends the feasible hidden_size BEYOND it: T=1 B=1 input_size=8
     * hidden_size=2048 at float16 does not fit without it and does with it.
     *
     * chunkCols descends first because a wider column chunk is fewer DMA bursts; gBlock next,
     * because a gate chunk only re-stages the weight tile; then bBlock, because a batch block
     * re-walks the whole sequence and halving it doubles that; tBlock innermost, because a time
     * block only re-stages planes. All four are correctness-neutral: the kernel closes a short tail
     * block on every axis by construction, and a short column chunk was always handled
     * (`w = min(chunkCols, inputSize - col0)`).
     *
     * THE ELEMENT WIDTH REACHES THE PLAN TOO: LstmGradRegbaseSmall<T> calls Fill with sizeof(T),
     * so a host that always passed 4 would size for fp32 and the half kernel would read a layout
     * it did not lay out. */
    LstmGradRegbase::LstmGradRegbaseSmallUbLayout layout;
    int64_t t_block = 0;
    int64_t b_block = 0;
    int64_t g_block = 0;
    int64_t chunk_cols = 0;
    for (int64_t cc = kChunkCols; cc >= 8 && t_block == 0; cc /= 2) {
      for (int64_t gb = hidden; gb >= 1 && t_block == 0; gb = (gb > 1) ? ((gb + 1) / 2) : 0) {
        for (int64_t bb = batch; bb >= 1 && t_block == 0; bb = (bb > 1) ? ((bb + 1) / 2) : 0) {
            for (int64_t tb = time_step; tb >= 1; --tb) {
                const int64_t rows = tb * bb;
                const int64_t mb = (rows < kMBlock) ? rows : kMBlock;
                layout.Fill(tb, bb, hidden, cc, mb, elem_bytes, gb);
                if (layout.totalBytes <= budget) {
                    t_block = tb;
                    b_block = bb;
                    g_block = gb;
                    chunk_cols = cc;
                    break;
                }
                /* The plan is linear in tb, so jump to the largest tb the measured bytes-per-step
                 * allows rather than walking one step at a time over a long sequence. */
                if (tb > 8) {
                    const int64_t per = layout.totalBytes / tb;
                    const int64_t guess = (per > 0) ? (budget / per) : 1;
                    if (guess >= 1 && guess < tb - 1) {
                        tb = guess + 2; // the decrement then lands on guess+1 and the walk continues
                    }
                }
            }
        }
      }
    }
    if (t_block == 0) {
        layout.Fill(1, 1, hidden, 8, 1, elem_bytes, 1);
        return Refuse("the backward does not fit in UB at hidden_size " + std::to_string(hidden) +
                      " even with one timestep, one batch row, one gate row and the narrowest column "
                      "chunk: need " + std::to_string(layout.totalBytes) + " bytes, budget " +
                      std::to_string(budget));
    }
    /* TEST SCAFFOLDING. Two environment variables override what the budget picked, so one shape can
     * be run with a different number of time blocks or cores than it would otherwise get -- the only
     * way to vary those two separately while everything else stays fixed. Both are inert when unset,
     * and neither is read by any production path; the ST harness never sets them. Forcing tBlock
     * ABOVE what the budget allows overflows UB, so only force it downward. */
    if (const char *env = std::getenv("LSTM_GRAD_TBLOCK")) {
        const int64_t v = std::atoll(env);
        if (v >= 1) {
            t_block = (v < time_step) ? v : time_step;
        }
    }
    const int64_t rows = t_block * b_block;
    const int64_t m_block = (rows < kMBlock) ? rows : kMBlock;
    layout.Fill(t_block, b_block, hidden, chunk_cols, m_block, elem_bytes, g_block);

    const int64_t num_i_chunks = LstmGradRegbase::CeilDivI64(input_size, chunk_cols);
    int64_t used_cores = num_i_chunks + 1;
    if (const char *env = std::getenv("LSTM_GRAD_CORES")) {
        const int64_t v = std::atoll(env);
        if (v >= 1) {
            used_cores = v;
        }
    }
    if (used_cores > kMaxCores) {
        used_cores = kMaxCores;
    }
    if (used_cores < 1) {
        used_cores = 1;
    }

    LstmGradTilingResult r;
    r.data.timeStep = time_step;
    r.data.batch = batch;
    r.data.inputSize = input_size;
    r.data.hiddenSize = hidden;
    r.data.isBias = has_bias ? 1 : 0;
    r.data.direction = 0; // UNIDIRECTIONAL
    r.data.gateOrder = 1; // "ifjo" -- the physical slot order of w's rows, matching the forward
    r.data.usedCores = used_cores;
    r.data.tBlock = t_block;
    r.data.bBlock = b_block;
    r.data.gBlock = g_block;
    r.data.chunkCols = chunk_cols;
    r.data.mBlock = m_block;
    r.data.numIChunks = num_i_chunks;

    r.block_dim = static_cast<uint32_t>(used_cores);
    /* See the note on the field. Zero at fp32, where dw and db ARE the accumulators. */
    r.workspace_floats =
        (elem_bytes == kFp32Bytes) ? 0 : LstmGradRegbase::LstmGradRegbaseSmallUbLayout::GATE_NUM * hidden * (input_size + hidden + 1);
    r.ok = true;
    return r;
}

} // namespace npu_vf_testkits
