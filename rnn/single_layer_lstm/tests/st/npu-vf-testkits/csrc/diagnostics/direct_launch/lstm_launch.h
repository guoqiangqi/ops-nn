/**
 * Host-callable declarations for the diagnostic direct launch.
 *
 * The kernel itself lives in the ops-nn checkout; only this declaration and the <<<>>> wrapper in
 * lstm_launch.inc belong to this package. The wrapper TUs mix host and device code.
 */

#ifndef NPU_VF_TESTKITS_LSTM_LAUNCH_H
#define NPU_VF_TESTKITS_LSTM_LAUNCH_H

#include <cstdint>

#ifndef GM_ADDR
#define GM_ADDR void *
#endif

extern "C" {

/* One call = one FullLayer: one layer, one direction, the whole time axis.
 *
 * `tiling` is a device buffer holding a SingleLayerLstmTilingData filled by the host (see
 * ../tiling/lstm_tiling.h). `workspace` must be at least LstmWorkspaceFloats() FLOATS at every dtype:
 * the four buffers behind it are the recurrence's own, and those are fp32 whatever the caller sent.
 * The kernel does no capacity test, by design.
 *
 * THREE ENTRY POINTS, ONE PER DTYPE_W. The suffix names the dtype of w, init_h, init_c and y.
 * x, b and the seven saved-state/gate outputs are FP32 in all three variants.
 *
 * They exist as three symbols rather than one dtype argument because the kernel is compiled once
 * per width (DTYPE_W), the same way the ops packaging builds one binary per entry of the operator's
 * binary config. See lstm_launch.inc; sharing source does not make this an OPP-path test.
 */
#define SLL_DECLARE_LAUNCH(suffix)                                                                      \
    void launch_single_layer_lstm_##suffix(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR init_h,             \
                                           GM_ADDR init_c, GM_ADDR seq_length, GM_ADDR y,               \
                                           GM_ADDR output_h, GM_ADDR output_c, GM_ADDR out_i,           \
                                           GM_ADDR out_j, GM_ADDR out_f, GM_ADDR out_o,                 \
                                           GM_ADDR out_tanhc, GM_ADDR workspace, GM_ADDR tiling,        \
                                           uint32_t block_dim, void *stream)

SLL_DECLARE_LAUNCH(fp32);
SLL_DECLARE_LAUNCH(fp16);
SLL_DECLARE_LAUNCH(bf16);

#undef SLL_DECLARE_LAUNCH
}

#endif // NPU_VF_TESTKITS_LSTM_LAUNCH_H
