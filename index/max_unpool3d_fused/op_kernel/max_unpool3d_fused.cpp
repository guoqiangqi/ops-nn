/*!
 * \file max_unpool3d_fused.cpp
 * \brief kernel entry
 */
#include "max_unpool3d_fused.h"

template <uint32_t schMode>
__global__ __aicore__ void max_unpool3d_fused(GM_ADDR self, GM_ADDR indices, GM_ADDR out,
                                              GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MaxUnpool3dFusedTilingData);
    GET_TILING_DATA_WITH_STRUCT(MaxUnpool3dFusedTilingData, tilingData, tiling);
    NsMaxUnpool3dFused::MaxUnpool3dFused<DTYPE_SELF, DTYPE_INDICES> op;
    op.Init(self, indices, out, workspace, &tilingData);
    op.Process();
}
