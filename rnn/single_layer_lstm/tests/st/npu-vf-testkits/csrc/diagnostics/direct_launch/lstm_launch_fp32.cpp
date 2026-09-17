/**
 * SingleLayerLstm direct launch, float. See lstm_launch.inc for why each width is its own translation
 * unit and why the entry symbol is renamed.
 *
 * Bias is FP32 in every dtype combination, including this FP32 instance.
 */

#define DTYPE_W float
#define SLL_ENTRY single_layer_lstm_fp32
#define SLL_LAUNCH launch_single_layer_lstm_fp32

#include "lstm_launch.inc"
