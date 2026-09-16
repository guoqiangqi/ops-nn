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

/* One call = the backward of one FullLayer. No seq_length: the kernel's argument list here is
 * shorter than the operator's OpDef for that reason.
 *
 * `workspace` is the fp32 accumulator pair for dw and db -- [4H, I+H] then [4H] floats, ZEROED by
 * the caller. It is unused and may be null at float32, where dw and db are their own accumulators;
 * at half and bfloat16 the per-time-block partial sums are added into it and narrowed once at the
 * end, because adding them at the operator's own width rounds every partial (measured mare 11.4 on
 * dw, 14.9 on db at T=64 B=2 I=128 H=128 bfloat16, against a limit of 2.0).
 * PlanLstmGradTiling reports the element count. */
void launch_single_layer_lstm_grad_fp32(GM_ADDR x, GM_ADDR w, GM_ADDR init_h, GM_ADDR init_c, GM_ADDR h,
                                        GM_ADDR c, GM_ADDR dy, GM_ADDR dh, GM_ADDR dc, GM_ADDR i, GM_ADDR j,
                                        GM_ADDR f, GM_ADDR o, GM_ADDR tanhct, GM_ADDR dw, GM_ADDR db,
                                        GM_ADDR dx, GM_ADDR dh_prev, GM_ADDR dc_prev, GM_ADDR workspace,
                                        GM_ADDR tiling, uint32_t block_dim, void *stream);

/* half. The OpDef declares {DT_FLOAT, DT_FLOAT16} on every tensor and the shipped class is
 * templated, so this is the same kernel at the other width -- not a second implementation. */
void launch_single_layer_lstm_grad_fp16(GM_ADDR x, GM_ADDR w, GM_ADDR init_h, GM_ADDR init_c, GM_ADDR h,
                                        GM_ADDR c, GM_ADDR dy, GM_ADDR dh, GM_ADDR dc, GM_ADDR i, GM_ADDR j,
                                        GM_ADDR f, GM_ADDR o, GM_ADDR tanhct, GM_ADDR dw, GM_ADDR db,
                                        GM_ADDR dx, GM_ADDR dh_prev, GM_ADDR dc_prev, GM_ADDR workspace,
                                        GM_ADDR tiling, uint32_t block_dim, void *stream);

/* bfloat16_t. Same 2-byte path as half through LoadF32 / StoreF32; the OpDef and the ascend950
 * binary config declare it alongside the other two. */
void launch_single_layer_lstm_grad_bf16(GM_ADDR x, GM_ADDR w, GM_ADDR init_h, GM_ADDR init_c, GM_ADDR h,
                                        GM_ADDR c, GM_ADDR dy, GM_ADDR dh, GM_ADDR dc, GM_ADDR i, GM_ADDR j,
                                        GM_ADDR f, GM_ADDR o, GM_ADDR tanhct, GM_ADDR dw, GM_ADDR db,
                                        GM_ADDR dx, GM_ADDR dh_prev, GM_ADDR dc_prev, GM_ADDR workspace,
                                        GM_ADDR tiling, uint32_t block_dim, void *stream);
}

#endif // NPU_VF_TESTKITS_LSTM_GRAD_LAUNCH_H
