/**
 * Launch declaration for g++. See lstm_grad_launch.cpp for why only path S is offered.
 */

#ifndef NPU_VF_TESTKITS_LSTM_GRAD_LAUNCH_H
#define NPU_VF_TESTKITS_LSTM_GRAD_LAUNCH_H

#include <cstdint>

#ifndef GM_ADDR
#define GM_ADDR void *
#endif

extern "C" {

/* One call = the backward of one FullLayer. Path S needs no workspace and no seq_length: the
 * kernel's argument list here is shorter than the operator's OpDef for exactly that reason. */
void launch_single_layer_lstm_grad_fp32(GM_ADDR x, GM_ADDR w, GM_ADDR init_h, GM_ADDR init_c, GM_ADDR h,
                                        GM_ADDR c, GM_ADDR dy, GM_ADDR dh, GM_ADDR dc, GM_ADDR i, GM_ADDR j,
                                        GM_ADDR f, GM_ADDR o, GM_ADDR tanhct, GM_ADDR dw, GM_ADDR db,
                                        GM_ADDR dx, GM_ADDR dh_prev, GM_ADDR dc_prev, GM_ADDR tiling,
                                        uint32_t block_dim, void *stream);
}

#endif // NPU_VF_TESTKITS_LSTM_GRAD_LAUNCH_H
