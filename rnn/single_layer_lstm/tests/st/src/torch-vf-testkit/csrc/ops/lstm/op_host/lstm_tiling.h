/**
 * Host-side tiling for the testkit -- no gert, no CANN ops headers.
 *
 * SingleLayerLstmTilingFunc (op_host/arch35/single_layer_lstm_tiling.cpp) does the same arithmetic,
 * but it reads its shapes out of a gert::TilingContext and reports through OP_LOGE. This testkit
 * has neither. What it does have is the same two headers the operator itself decides with --
 * single_layer_lstm_budget.h and single_layer_lstm_layout.h, both plain C++ -- so the decision is
 * shared, not reimplemented. Only the plumbing differs.
 */

#ifndef NPU_VF_TESTKITS_LSTM_TILING_H
#define NPU_VF_TESTKITS_LSTM_TILING_H

#include <cstdint>
#include <string>

#include "single_layer_lstm_tiling_data.h"

namespace npu_vf_testkits {

struct LstmTilingResult {
    SingleLayerLstmTilingData data{};
    uint64_t workspace_floats = 0; // operator area only; the caller adds any system reserve
    bool ok = false;
    std::string why; // why it was refused, empty when ok
};

/* Decide the tiling for one FullLayer.
 *
 * Refuses rather than clamps. A shape that does not fit must come back as an error the caller can
 * print: clamping to something that does fit would run a different problem than the one asked for,
 * and the caller would never know.
 *
 * `seq_len_max` of 0 means "not given" and falls back to `time_step`.
 *
 * `in_bytes` is the caller's element width -- 4 for fp32, 2 for fp16 and bf16. It changes what the
 * projection accepts and nothing else: phase A carries the caller's width, and phase B and the
 * epilogue are fp32 at every dtype. In particular input_size's alignment follows it and
 * hidden_size's does not.
 *
 * input_size/hidden are physical storage widths. logical_input_size/logical_hidden must be
 * supplied from the original, unfused parameter shapes. Storage must be their ceiling to 8
 * elements (a zero logical input uses one block); zero logical hidden is refused.
 */
LstmTilingResult PlanLstmTiling(uint32_t time_step, uint32_t batch, uint32_t input_size, uint32_t hidden,
                                uint32_t seq_len_max, uint32_t in_bytes,
                                uint32_t logical_input_size, uint32_t logical_hidden);

} // namespace npu_vf_testkits

#endif // NPU_VF_TESTKITS_LSTM_TILING_H
