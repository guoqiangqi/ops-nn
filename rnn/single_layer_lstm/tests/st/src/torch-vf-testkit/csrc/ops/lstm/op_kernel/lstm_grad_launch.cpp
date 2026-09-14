/**
 * <<<>>> launcher for SingleLayerLstmGrad -- path S only. Compiled by bisheng.
 *
 * WHY NOT #include THE GRAD KERNEL THE WAY THE FORWARD DOES.
 *
 * single_layer_lstm_grad.cpp dispatches on a tiling key across sixteen legacy variants plus path S,
 * and the legacy arms drag in SingleLayerLstmGradTilingData, TCubeTiling, two matmul objects and the
 * build-injected DTYPE_W / MM_CFG macros. Direct launch has none of that and needs none of it: on
 * Ascend 950 the only arm that exists is key 20000, and it is self-contained -- one tiling struct,
 * one class, AIV-only, zero workspace, zero cross-core sync.
 *
 * So this file writes its own __global__ entry that instantiates the shipped
 * LstmGradRegbase::LstmGradRegbaseSmall directly. The class is not copied and not edited; what is
 * skipped is a key dispatch with exactly one reachable arm.
 *
 * The consequence is worth stating plainly: a shape outside path S's window does NOT fall back to
 * the legacy pipeline here, it is refused on the host. That is deliberate -- the legacy arms have
 * never been verified on Ascend 950 (their tiling even carries a 950-specific core-count hack whose
 * comment says batch-mode launches fail to schedule there), so quietly running one would report a
 * result nobody can vouch for.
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

/* ONE ENTRY PER ELEMENT WIDTH, AND THE LIBRARY OPERATOR SUPPORTS BOTH.
 *
 * `single_layer_lstm_grad_def.cpp` declares every input and output as {DT_FLOAT, DT_FLOAT16}, and
 * the shipped class is templated: LoadF32<T> casts up on the way in, StoreF32<T> casts down with
 * CAST_RINT on the way out, and layout_.Fill takes sizeof(T) so the UB plan follows the width. The
 * operator's own entry instantiates LstmGradRegbaseSmall<DTYPE_W> for exactly that reason -- w's
 * width, not x's: x is DT_FLOAT in all three dtype rows of the OpDef.
 *
 * This file used to hardcode <float> under a comment reading "fp32 only, like the forward". That
 * was wrong twice over: the forward has taken three widths for a while, and the LIBRARY backward
 * was never fp32-only -- the restriction lived here, in the tiling's hardcoded 4 bytes and in the
 * plugin's scope check, not in the operator. Both entries live in this one translation unit
 * because this launcher instantiates the class directly and so has no DTYPE_W collision to route
 * around; the forward needs three translation units only because it compiles the operator's own
 * source.
 *
 * ALL THREE WIDTHS ARE OFFERED. bf16 was added to the OpDef and to the ascend950 binary config in
 * the same change that added it here, so the declaration and the binary agree; the class needed no
 * edit at all -- LoadF32<T> / StoreF32<T> already carry the 2-byte path that half uses.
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
