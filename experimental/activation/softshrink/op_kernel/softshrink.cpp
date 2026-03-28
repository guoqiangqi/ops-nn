#include "softshrink.h"

using namespace AscendC;

template <typename D_T_X, int BUFFER_MODE>
__global__ __aicore__ void softshrink(
    GM_ADDR input_x, GM_ADDR output_y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftshrinkTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftshrinkTilingData, tilingData, tiling);
    NsSoftshrink::Softshrink<D_T_X, BUFFER_MODE> op;
    op.Init(input_x, output_y, &tilingData);
    op.Process();
}
