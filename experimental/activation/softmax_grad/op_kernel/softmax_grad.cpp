/**
 * SoftmaxGrad aicore kernel entry
 */

#include "softmax_grad.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace SoftmaxGrad;

extern "C" __global__ __aicore__
void softmax_grad(
    GM_ADDR gradSoftmax,
    GM_ADDR softmax,
    GM_ADDR gradX,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    // 从 tiling bytes 解析出 SoftmaxGradTilingData
    // 这里按 heaviside/fatrelu_mul 风格走 GET_TILING_DATA 宏
    GET_TILING_DATA(tilingData, tiling);

    (void)workspace; // 当前未使用 workspace

#if __CCE_AICORE__ == 220
    if (TILING_KEY_IS(1)) {
        SoftmaxGradND<half> op;
        // 注意：softmax 在前，gradSoftmax 在后
        op.Init(softmax, gradSoftmax, gradX, workspace, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        SoftmaxGradND<float> op;
        op.Init(softmax, gradSoftmax, gradX, workspace, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(3)) {
        SoftmaxGradND<bfloat16_t> op;
        op.Init(softmax, gradSoftmax, gradX, workspace, &tilingData);
        op.Process();
    }
#else
    SoftmaxGradND<float> op;
    op.Init(softmax, gradSoftmax, gradX, workspace, &tilingData);
    op.Process();
#endif

}
