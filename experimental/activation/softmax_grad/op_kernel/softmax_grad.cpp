#include "softmax_grad.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_grad_tiling_key.h"

using namespace SoftmaxGrad;

enum class SoftmaxGradTilingKeyEnum : uint32_t {
    TILING_KEY_FP16 = 0,
    TILING_KEY_FP32 = 1,
    TILING_KEY_BF16 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void softmax_grad(GM_ADDR gradOutput,
                                        GM_ADDR output,
                                        GM_ADDR out,
                                        GM_ADDR workspace,
                                        GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftmaxGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxGradTilingData, tilingData, tiling);

    if constexpr (schMode == static_cast<uint32_t>(SoftmaxGradTilingKeyEnum::TILING_KEY_FP16)) {
        SoftmaxGradND<half> op;
        op.Init(gradOutput, output, out, workspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(SoftmaxGradTilingKeyEnum::TILING_KEY_FP32)) {
        SoftmaxGradND<float> op;
        op.Init(gradOutput, output, out, workspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(SoftmaxGradTilingKeyEnum::TILING_KEY_BF16)) {
        SoftmaxGradND<bfloat16_t> op;
        op.Init(gradOutput, output, out, workspace, &tilingData);
        op.Process();
    } else {
        SoftmaxGradND<float> op;
        op.Init(gradOutput, output, out, workspace, &tilingData);
        op.Process();
    }
}
