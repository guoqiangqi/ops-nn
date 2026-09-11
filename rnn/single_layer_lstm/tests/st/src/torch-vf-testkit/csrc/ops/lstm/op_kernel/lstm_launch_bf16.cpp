/**
 * SingleLayerLstm direct launch, bfloat16_t. See lstm_launch.inc for why each width is its own translation
 * unit and why the entry symbol is renamed.
 *
 * `b` is NOT bfloat16_t: the operator takes the bias as fp32 in every one of its dtype combinations,
 * because it reaches the cube through the bias table. The plugin converts it before the call.
 */

#define DTYPE_X bfloat16_t
#define SLL_ENTRY single_layer_lstm_bf16
#define SLL_LAUNCH launch_single_layer_lstm_bf16

#include "lstm_launch.inc"
