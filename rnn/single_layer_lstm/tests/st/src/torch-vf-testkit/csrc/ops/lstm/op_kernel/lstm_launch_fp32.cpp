/**
 * SingleLayerLstm direct launch, float. See lstm_launch.inc for why each width is its own translation
 * unit and why the entry symbol is renamed.
 *
 * `b` is NOT float: the operator takes the bias as fp32 in every one of its dtype combinations,
 * because it reaches the cube through the bias table. The plugin converts it before the call.
 */

#define DTYPE_W float
#define SLL_ENTRY single_layer_lstm_fp32
#define SLL_LAUNCH launch_single_layer_lstm_fp32

#include "lstm_launch.inc"
