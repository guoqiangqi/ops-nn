/**
 * <<<>>> launcher for SingleLayerLstmGrad -- path S only. Compiled by bisheng.
 *
 * WHY NOT #include THE GRAD KERNEL THE WAY THE FORWARD DOES.
 *
 * single_layer_lstm_grad.cpp dispatches on a tiling key across sixteen legacy variants plus path S,
 * and the legacy arms drag in SingleLayerLstmGradTilingData, TCubeTiling, two matmul objects and the
 * build-injected DTYPE_X / MM_CFG macros. Direct launch has none of that and needs none of it: on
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

extern "C" __global__ __aicore__ void single_layer_lstm_grad_small(
    GM_ADDR x, GM_ADDR w, GM_ADDR init_h, GM_ADDR init_c, GM_ADDR h, GM_ADDR c, GM_ADDR dy, GM_ADDR dh,
    GM_ADDR dc, GM_ADDR i, GM_ADDR j, GM_ADDR f, GM_ADDR o, GM_ADDR tanhct, GM_ADDR dw, GM_ADDR db,
    GM_ADDR dx, GM_ADDR dh_prev, GM_ADDR dc_prev, GM_ADDR tiling)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (g_coreType == AscendC::AIC) {
        return;
    }

    /* Same runtime read as the forward launcher -- byte-wise, because a whole-struct load off a
     * __gm__ pointer wants a Local Memory reference. */
    LstmGradRegbaseSmallTilingData td;
    {
        __gm__ uint8_t *src = reinterpret_cast<__gm__ uint8_t *>(tiling);
        uint8_t *dst = reinterpret_cast<uint8_t *>(&td);
        for (uint32_t n = 0; n < sizeof(LstmGradRegbaseSmallTilingData); ++n) {
            dst[n] = src[n];
        }
    }

    AscendC::TPipe pipe;
    LstmGradRegbase::LstmGradRegbaseSmall<float> op; // fp32 only, like the forward
    op.Init(x, w, init_h, init_c, h, c, dy, dh, dc, i, j, f, o, tanhct, dw, db, dx, dh_prev, dc_prev, &td, &pipe);
    op.Process();
#endif
}

extern "C" {

void launch_single_layer_lstm_grad_fp32(GM_ADDR x, GM_ADDR w, GM_ADDR init_h, GM_ADDR init_c, GM_ADDR h,
                                        GM_ADDR c, GM_ADDR dy, GM_ADDR dh, GM_ADDR dc, GM_ADDR i, GM_ADDR j,
                                        GM_ADDR f, GM_ADDR o, GM_ADDR tanhct, GM_ADDR dw, GM_ADDR db,
                                        GM_ADDR dx, GM_ADDR dh_prev, GM_ADDR dc_prev, GM_ADDR tiling,
                                        uint32_t block_dim, void *stream)
{
    single_layer_lstm_grad_small<<<block_dim, nullptr, stream>>>(x, w, init_h, init_c, h, c, dy, dh, dc, i, j, f,
                                                                 o, tanhct, dw, db, dx, dh_prev, dc_prev, tiling);
}
}
