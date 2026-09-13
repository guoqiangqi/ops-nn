/**
 * SingleLayerLstmGrad direct launch, half. See lstm_grad_launch.inc for why each width is its own
 * translation unit and why the entry symbol is renamed.
 *
 * Unlike the forward there is no fp32 exception among the arguments: path S takes no bias input at
 * all -- the backward PRODUCES db and never reads b -- so every buffer here is SLLG_DTYPE.
 */

#define SLLG_DTYPE half
#define SLLG_ENTRY single_layer_lstm_grad_small_fp16
#define SLLG_LAUNCH launch_single_layer_lstm_grad_fp16

#include "lstm_grad_launch.inc"
