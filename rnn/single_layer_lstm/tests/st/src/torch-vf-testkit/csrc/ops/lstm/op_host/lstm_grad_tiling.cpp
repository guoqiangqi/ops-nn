/**
 * See lstm_grad_tiling.h. Every constant and every gate below is taken from
 * single_layer_lstm_grad_tiling_arch35.cpp:33-37, :141, :200-215; keep them in step if that changes.
 */

#include "lstm_grad_tiling.h"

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
constexpr int64_t kMaxHidden = 64;        // one vector register row per gate: 256 bytes / 4 = 64 fp32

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
    /* Checked, not clamped. This number decides how much UB the plan claims; a wrong one either
     * refuses shapes that fit or admits shapes that do not, and neither shows up as a launch
     * failure. The kernel has exactly three instantiations (fp32, fp16, bf16), so exactly two
     * widths are reachable. */
    if (elem_bytes != 4 && elem_bytes != 2) {
        return Refuse("elem_bytes must be 4 (fp32) or 2 (fp16 / bf16); got " + std::to_string(elem_bytes));
    }
    if (hidden > kMaxHidden) {
        return Refuse("the backward's regbase path takes hidden_size <= " + std::to_string(kMaxHidden) +
                      "; got " + std::to_string(hidden) +
                      ". Everything above that falls to a legacy pipeline unverified on this SoC");
    }

    const int64_t m_all = time_step * batch;
    const int64_t m_block = (m_all < kMBlock) ? m_all : kMBlock;

    /* The caller's width, NOT kMaxHidden's 4. The two constants look alike and mean opposite things:
     * kMaxHidden counts fp32 LANES IN A VECTOR REGISTER and does not move with the dtype (the kernel
     * computes the whole recurrence in fp32 registers whatever it loaded), while this argument
     * counts BYTES IN UB and does. */
    LstmGradRegbase::LstmGradRegbaseSmallUbLayout layout;
    layout.Fill(time_step, batch, hidden, kChunkCols, m_block, elem_bytes);
    const int64_t budget = kUbBytes - kUbReserve;
    if (layout.totalBytes > budget) {
        return Refuse("the backward does not fit in UB at (T=" + std::to_string(time_step) + ", B=" +
                      std::to_string(batch) + ", H=" + std::to_string(hidden) + ", " +
                      std::to_string(elem_bytes) + "-byte elements): need " +
                      std::to_string(layout.totalBytes) + " bytes, budget " + std::to_string(budget));
    }

    const int64_t num_i_chunks = LstmGradRegbase::CeilDivI64(input_size, kChunkCols);
    int64_t used_cores = num_i_chunks + 1;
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
    r.data.chunkCols = kChunkCols;
    r.data.mBlock = m_block;
    r.data.numIChunks = num_i_chunks;
    r.data.reserved0 = 0;

    r.block_dim = static_cast<uint32_t>(used_cores);
    r.ok = true;
    return r;
}

} // namespace npu_vf_testkits
