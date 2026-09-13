/**
 * Launch declaration for g++. See lstm_grad_launch.inc for why only path S is offered.
 */

#ifndef NPU_VF_TESTKITS_LSTM_GRAD_LAUNCH_H
#define NPU_VF_TESTKITS_LSTM_GRAD_LAUNCH_H

#include <cstdint>

#ifndef GM_ADDR
#define GM_ADDR void *
#endif

extern "C" {

/* One call = the backward of one FullLayer. Path S needs no workspace and no seq_length: the
 * kernel's argument list here is shorter than the operator's OpDef for exactly that reason.
 *
 * THREE ENTRY POINTS, ONE PER ELEMENT WIDTH, and the suffix names the width of EVERY buffer --
 * inputs, archived gates and all five gradients alike. The forward's `b` exception has no
 * counterpart here: path S never reads a bias, it only writes db.
 *
 * They exist as three symbols rather than one dtype argument because the kernel is a template over
 * its element type and every GM pointer it holds is typed T
 * (single_layer_lstm_grad_regbase_small.h:132-149, :701-703). Picking the wrong one is not a link
 * error and not a runtime fault -- it is a reinterpretation of the caller's bytes -- so the choice
 * belongs at the one place that knows the dtype. See LstmGradLaunchFor in op_plugin/lstm_plugin.cpp,
 * which returns nullptr rather than a default.
 */
#define SLLG_DECLARE_LAUNCH(suffix)                                                                  \
    void launch_single_layer_lstm_grad_##suffix(GM_ADDR x, GM_ADDR w, GM_ADDR init_h, GM_ADDR init_c, \
                                                GM_ADDR h, GM_ADDR c, GM_ADDR dy, GM_ADDR dh,        \
                                                GM_ADDR dc, GM_ADDR i, GM_ADDR j, GM_ADDR f,         \
                                                GM_ADDR o, GM_ADDR tanhct, GM_ADDR dw, GM_ADDR db,   \
                                                GM_ADDR dx, GM_ADDR dh_prev, GM_ADDR dc_prev,        \
                                                GM_ADDR tiling, uint32_t block_dim, void *stream)

SLLG_DECLARE_LAUNCH(fp32);
SLLG_DECLARE_LAUNCH(fp16);
SLLG_DECLARE_LAUNCH(bf16);

#undef SLLG_DECLARE_LAUNCH
}

#endif // NPU_VF_TESTKITS_LSTM_GRAD_LAUNCH_H
