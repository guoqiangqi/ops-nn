/**
 * <<<>>> launcher for SingleLayerLstm -- compiled by bisheng.
 *
 * WHY THE KERNEL IS #included RATHER THAN LINKED.
 *
 * The operator's kernel ends with
 *
 *     REGISTER_TILING_DEFAULT(SingleLayerLstmTilingData);
 *     GET_TILING_DATA_WITH_STRUCT(SingleLayerLstmTilingData, tilingData, tiling);
 *
 * and neither macro comes from a header. The ops build generates them per operator
 * (CANN's asc_op_compile_base/asc_op_compiler/get_op_tiling.py:553-586) and the version it
 * generates BAKES THE TILING BYTES IN AS A COMPILE-TIME ARRAY -- one specialised binary per tiling
 * key. That is the right thing for a shipped binary kernel and the wrong thing here: direct launch
 * has no tiling key, it hands the kernel a buffer at runtime.
 *
 * So this file supplies the two macros in the runtime-reading form, then compiles the operator's
 * own source in the same translation unit. The kernel is still exactly the file that ships -- it is
 * not copied, and it is not edited. Only the two macros around it differ, which is precisely the
 * difference between "binary kernel with a tiling key" and "direct launch".
 *
 * Consequence: single_layer_lstm.cpp must NOT also be listed in LSTM_KERNEL_SRCS, or it would be
 * compiled twice and the symbol defined twice.
 */

#include "kernel_operator.h"

/* REGISTER_TILING_DEFAULT already comes from CANN (kernel_utils_macros.h:394); leave it alone.
 *
 * GET_TILING_DATA_WITH_STRUCT does not, so define it to read the struct out of GM at runtime.
 * It has to be byte-wise: a whole-struct load off a __gm__ pointer does not compile ("1st argument
 * is in address space __gm__, but parameter must be in Local Memory") because the implicit copy
 * constructor takes a Local Memory reference. Scalar __gm__ loads are fine, and sizeof is 52 bytes
 * read once per launch. */
#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg)                                    \
    tiling_struct tiling_data;                                                                                 \
    {                                                                                                          \
        __gm__ uint8_t *__tsrc = reinterpret_cast<__gm__ uint8_t *>(tiling_arg);                               \
        uint8_t *__tdst = reinterpret_cast<uint8_t *>(&tiling_data);                                           \
        for (uint32_t __i = 0; __i < sizeof(tiling_struct); ++__i) {                                           \
            __tdst[__i] = __tsrc[__i];                                                                         \
        }                                                                                                      \
    }

#include "single_layer_lstm.cpp" // the operator's kernel, from ${SLL_ROOT}/op_kernel/arch35

extern "C" {

void launch_single_layer_lstm_fp32(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR init_h, GM_ADDR init_c,
                                   GM_ADDR seq_length, GM_ADDR y, GM_ADDR output_h, GM_ADDR output_c,
                                   GM_ADDR out_i, GM_ADDR out_j, GM_ADDR out_f, GM_ADDR out_o,
                                   GM_ADDR out_tanhc, GM_ADDR workspace, GM_ADDR tiling, uint32_t block_dim,
                                   void *stream)
{
    /* block_dim is tilingData.blockDim = batch / rowsPerBlock, decided on the host. The kernel reads
     * the same number back out of the tiling buffer, so the two must agree; passing anything else
     * gives clusters that index rows nobody owns. */
    single_layer_lstm<<<block_dim, nullptr, stream>>>(x, w, b, init_h, init_c, seq_length, y, output_h, output_c,
                                                      out_i, out_j, out_f, out_o, out_tanhc, workspace, tiling);
}
}
