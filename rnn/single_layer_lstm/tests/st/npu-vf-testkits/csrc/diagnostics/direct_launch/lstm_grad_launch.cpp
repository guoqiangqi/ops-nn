/**
 * <<<>>> launcher for SingleLayerLstmGrad -- path S only. Compiled by bisheng.
 *
 * This diagnostic owns a small __global__ entry, not the backward arithmetic:
 * it directly instantiates the production LstmGradRegbaseSmall class. It bypasses
 * the production entry's tiling-key dispatch and cannot validate that dispatch.
 * Unsupported planner shapes are rejected; there is no legacy fallback.
 * Narrow dtypes need the FP32 accumulator workspace described in lstm_grad_launch.h.
 */

#include "kernel_operator.h"

#include "single_layer_lstm_grad_regbase_tiling_data.h" // <cstdint> only, safe in every pass

/* THE GUARD IS NOT OPTIONAL. bisheng compiles a -xasc file in more than one pass, and in one of
 * them __NPU_ARCH__ is not defined at all. `single_layer_lstm_grad_regbase_small.h` opens with
 * `namespace Micro = AscendC::MicroAPI;`, and that alias is itself declared only under
 * `__NPU_ARCH__ == 3510` (asc/impl/basic_api/kernel_macros.h:125-127) -- so including it
 * unconditionally fails the pass where the macro is absent. The operator's own
 * single_layer_lstm_grad.cpp guards the same include the same way. */
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "single_layer_lstm_grad_regbase_small.h"
#endif

/* Three diagnostic instances: float, half and bfloat16_t. The production class is
 * templated, so all three can share this TU without copying its computation.
 *
 * THE ARCH GUARD IS INSIDE THE BODY, NOT AROUND THE DEFINITION. bisheng compiles this file in more
 * than one pass and only one of them has __NPU_ARCH__ == 3510. A definition that exists only in
 * that pass leaves the plugin linking against an undefined symbol -- measured: `undefined symbol:
 * launch_single_layer_lstm_grad_fp32` at import. Guarding the body instead keeps the symbol in
 * every pass and merely empties it where the arch is not this one. */
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#define LSTM_GRAD_BODY(ELEM)                                                                                   \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                                             \
    if (g_coreType == AscendC::AIC) {                                                                           \
        return;                                                                                                 \
    }                                                                                                           \
    /* Byte-wise, because a whole-struct load off a __gm__ pointer wants a Local Memory ref. */                \
    LstmGradRegbaseSmallTilingData td;                                                                          \
    {                                                                                                           \
        __gm__ uint8_t *src = reinterpret_cast<__gm__ uint8_t *>(tiling);                                       \
        uint8_t *dst = reinterpret_cast<uint8_t *>(&td);                                                        \
        for (uint32_t n = 0; n < sizeof(LstmGradRegbaseSmallTilingData); ++n) {                                 \
            dst[n] = src[n];                                                                                    \
        }                                                                                                       \
    }                                                                                                           \
    AscendC::TPipe pipe;                                                                                         \
    LstmGradRegbase::LstmGradRegbaseSmall<ELEM> op;                                                              \
    op.Init(x, w, init_h, init_c, h, c, dy, dh, dc, i, j, f, o, tanhct, dw, db, dx, dh_prev, dc_prev,          \
            workspace, &td, &pipe);                                                                                              \
    op.Process();
#else
#define LSTM_GRAD_BODY(ELEM)
#endif

#define LSTM_GRAD_DEFINE_ENTRY(SUFFIX, ELEM)                                                                   \
    extern "C" __global__ __aicore__ void single_layer_lstm_grad_small_##SUFFIX(                                \
        GM_ADDR x, GM_ADDR w, GM_ADDR init_h, GM_ADDR init_c, GM_ADDR h, GM_ADDR c, GM_ADDR dy, GM_ADDR dh,     \
        GM_ADDR dc, GM_ADDR i, GM_ADDR j, GM_ADDR f, GM_ADDR o, GM_ADDR tanhct, GM_ADDR dw, GM_ADDR db,         \
        GM_ADDR dx, GM_ADDR dh_prev, GM_ADDR dc_prev, GM_ADDR workspace, GM_ADDR tiling)                        \
    {                                                                                                           \
        LSTM_GRAD_BODY(ELEM)                                                                                     \
    }

LSTM_GRAD_DEFINE_ENTRY(fp32, float)
LSTM_GRAD_DEFINE_ENTRY(fp16, half)
LSTM_GRAD_DEFINE_ENTRY(bf16, bfloat16_t)

#define LSTM_GRAD_DEFINE_LAUNCH(SUFFIX)                                                                        \
    void launch_single_layer_lstm_grad_##SUFFIX(                                                                \
        GM_ADDR x, GM_ADDR w, GM_ADDR init_h, GM_ADDR init_c, GM_ADDR h, GM_ADDR c, GM_ADDR dy, GM_ADDR dh,     \
        GM_ADDR dc, GM_ADDR i, GM_ADDR j, GM_ADDR f, GM_ADDR o, GM_ADDR tanhct, GM_ADDR dw, GM_ADDR db,         \
        GM_ADDR dx, GM_ADDR dh_prev, GM_ADDR dc_prev, GM_ADDR workspace, GM_ADDR tiling, uint32_t block_dim,   \
        void *stream)                                                                                           \
    {                                                                                                           \
        single_layer_lstm_grad_small_##SUFFIX<<<block_dim, nullptr, stream>>>(                                  \
            x, w, init_h, init_c, h, c, dy, dh, dc, i, j, f, o, tanhct, dw, db, dx, dh_prev, dc_prev,          \
            workspace, tiling);                                                                                 \
    }

extern "C" {

LSTM_GRAD_DEFINE_LAUNCH(fp32)
LSTM_GRAD_DEFINE_LAUNCH(fp16)
LSTM_GRAD_DEFINE_LAUNCH(bf16)

} // extern "C"
