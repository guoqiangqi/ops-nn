/*!
 * \file block_lstm_fp16.cpp
 * \brief FP16 entry for BlockLSTM forward. Includes the same impl as FP32
 *        but with DTYPE=half via KERNEL_USE_FP16 macro.
 */
#define KERNEL_USE_FP16
#include "block_lstm.cpp"
