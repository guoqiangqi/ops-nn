/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 */

#ifndef RE_LU_GRAD_H
#define RE_LU_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "re_lu_grad_broadcast.h"
#include "re_lu_grad_normal.h"
#include "re_lu_grad_tiling_data.h"
#include "re_lu_grad_tiling_key.h"

template <uint32_t schMode>
__global__ __aicore__ void re_lu_grad(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                       GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ReLUGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(ReLUGradTilingData, tilingData, tiling);

    if constexpr (schMode == RE_LU_GRAD_TPL_SCH_MODE_BROADCAST) {
        NsReLUGrad::ReLUGradBroadcast<DTYPE_X> op;
        op.Init(x, y, z, &tilingData);
        op.Process();
    } else {
        NsReLUGrad::ReLUGradNormal<DTYPE_X> op;
        op.Init(x, y, z, &tilingData);
        op.Process();
    }
}

#endif // RE_LU_GRAD_H
