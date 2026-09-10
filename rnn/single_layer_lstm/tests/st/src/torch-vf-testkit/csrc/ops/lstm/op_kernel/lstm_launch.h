/**
 * Launch declaration for g++.
 *
 * The kernel itself lives in the ops-nn checkout; only this declaration and the <<<>>> wrapper in
 * lstm_launch.cpp belong to this package.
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
 * op_host/lstm_tiling.h). `workspace` must be at least LstmWorkspaceFloats() floats -- the kernel
 * does no capacity test, by design.
 */
void launch_single_layer_lstm_fp32(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR init_h, GM_ADDR init_c,
                                   GM_ADDR seq_length, GM_ADDR y, GM_ADDR output_h, GM_ADDR output_c,
                                   GM_ADDR out_i, GM_ADDR out_j, GM_ADDR out_f, GM_ADDR out_o,
                                   GM_ADDR out_tanhc, GM_ADDR workspace, GM_ADDR tiling,
                                   uint32_t block_dim, void *stream);
}

#endif // NPU_VF_TESTKITS_LSTM_LAUNCH_H
