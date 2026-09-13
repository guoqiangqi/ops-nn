/**
 * SingleLayerLstmGrad direct launch, bfloat16_t. See lstm_grad_launch.inc for why each width is its
 * own translation unit and why the entry symbol is renamed.
 *
 * Unlike the forward there is no fp32 exception among the arguments: path S takes no bias input at
 * all -- the backward PRODUCES db and never reads b -- so every buffer here is SLLG_DTYPE.
 *
 * THIS TU COMPILES EVEN THOUGH SingleLayerLstmGrad's OpDef HAD NO bf16, and the two facts do not
 * contradict each other. LstmGradRegbaseSmall is a template over T and reaches the dtype only
 * through LoadF32 / StoreF32 (single_layer_lstm_grad_regbase_small.h:60-85), whose 16-bit arm is
 * written once for "not float" and is what half already uses. The OpDef governs the packaged
 * operator -- which entries get built into a binary and which dtypes aclnnLstmBackward will accept
 * -- and direct launch goes through neither. Declaring bf16 there is a separate change, made for
 * the production path, not a precondition for this one.
 */

#define SLLG_DTYPE bfloat16_t
#define SLLG_ENTRY single_layer_lstm_grad_small_bf16
#define SLLG_LAUNCH launch_single_layer_lstm_grad_bf16

#include "lstm_grad_launch.inc"
