/**
 * The body of every SingleLayerLstm direct-launch translation unit. Included once per dtype by
 * lstm_launch_fp32.cpp / _fp16.cpp / _bf16.cpp, each of which defines the three macros below first.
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
 * not copied, and it is not edited. Only the macros around it differ, which is precisely the
 * difference between "binary kernel with a tiling key" and "direct launch".
 *
 * WHY THERE ARE THREE TRANSLATION UNITS AND NOT ONE.
 *
 * The kernel names its element type DTYPE_W -- w's width, not x's, because x is DT_FLOAT in
 * all three combinations -- which the ops packaging injects once per entry of
 * config/ascend950/single_layer_lstm_binary.json. Direct launch has no packaging, so each width
 * needs its own compile -- and each compile defines the same entry symbol. SLL_ENTRY renames it, so
 * the three land side by side in one shared object instead of colliding at link.
 *
 * The rename is a #define of the FUNCTION NAME only. It cannot reach the operator's own #include
 * lines: a quoted header name is not macro-expanded.
 *
 * Required from the includer:
 *   DTYPE_W       float, half or bfloat16_t
 *   SLL_ENTRY     the renamed kernel entry symbol
 *   SLL_LAUNCH    the exported launcher symbol
 *
 * Consequence: single_layer_lstm.cpp must NOT be listed in LSTM_KERNEL_SRCS, or it would be
 * compiled a fourth time with no DTYPE_W at all.
 */

#include "kernel_operator.h"

/* REGISTER_TILING_DEFAULT already comes from CANN (kernel_utils_macros.h:390); leave it alone.
 *
 * GET_TILING_DATA_WITH_STRUCT does not, so define it to read the struct out of GM at runtime.
 * It has to be byte-wise: a whole-struct load off a __gm__ pointer does not compile ("1st argument
 * is in address space __gm__, but parameter must be in Local Memory") because the implicit copy
 * constructor takes a Local Memory reference. Scalar __gm__ loads are fine; sizeof(tiling_struct)
 * is read once per launch. Rebuild the host and kernel together whenever the struct changes. */
#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg)                                    \
    tiling_struct tiling_data;                                                                                 \
    {                                                                                                          \
        __gm__ uint8_t *__tsrc = reinterpret_cast<__gm__ uint8_t *>(tiling_arg);                               \
        uint8_t *__tdst = reinterpret_cast<uint8_t *>(&tiling_data);                                           \
        for (uint32_t __i = 0; __i < sizeof(tiling_struct); ++__i) {                                           \
            __tdst[__i] = __tsrc[__i];                                                                         \
        }                                                                                                      \
    }

/* The rename, applied to the operator's source below and to the <<<>>> call site. */
#define single_layer_lstm SLL_ENTRY

#include "single_layer_lstm.cpp" // the operator's kernel, from ${SLL_ROOT}/op_kernel/arch35

extern "C" {

void SLL_LAUNCH(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR init_h, GM_ADDR init_c, GM_ADDR seq_length, GM_ADDR y,
                GM_ADDR output_h, GM_ADDR output_c, GM_ADDR out_i, GM_ADDR out_j, GM_ADDR out_f, GM_ADDR out_o,
                GM_ADDR out_tanhc, GM_ADDR workspace, GM_ADDR tiling, uint32_t block_dim, void *stream)
{
    /* block_dim is tilingData.blockDim = batch / rowsPerBlock, decided on the host. The kernel reads
     * the same number back out of the tiling buffer, so the two must agree; passing anything else
     * gives clusters that index rows nobody owns. */
    SLL_ENTRY<<<block_dim, nullptr, stream>>>(x, w, b, init_h, init_c, seq_length, y, output_h, output_c, out_i,
                                              out_j, out_f, out_o, out_tanhc, workspace, tiling);
}
}
