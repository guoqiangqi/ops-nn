#include "soft_shrink_grad.h"

using namespace AscendC;

template <typename D_T_X, int BUFFER_MODE>
__global__ __aicore__ void soft_shrink_grad(
    GM_ADDR grad_output, GM_ADDR self, GM_ADDR grad_input,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftShrinkGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftShrinkGradTilingData, tilingData, tiling);
    NsSoftShrinkGrad::SoftShrinkGrad<D_T_X, BUFFER_MODE> op;
    op.Init(grad_output, self, grad_input, &tilingData);
    op.Process();
}
