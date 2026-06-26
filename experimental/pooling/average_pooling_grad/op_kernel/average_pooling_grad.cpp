/**
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 */

/*!
 * \file average_pooling_grad.cpp
 * \brief AveragePoolingGrad kernel entry.
 */

#include "average_pooling_grad.h"
#include "average_pooling_grad_float_tiled.h"
#include "average_pooling_grad_float_no_overlap.h"

__global__ __aicore__ void average_pooling_grad(GM_ADDR orig_input_shape, GM_ADDR grad_output, GM_ADDR grad_input,
                                                GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)orig_input_shape;
    REGISTER_TILING_DEFAULT(AveragePoolingGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(AveragePoolingGradTilingData, tilingData, tiling);

    if (TILING_KEY_IS(1)) {
        NsAveragePoolingGrad::AveragePoolingGradFloatTiled op;
        op.Init(orig_input_shape, grad_output, grad_input, tilingData);
        op.Process();
        return;
    }
    if (TILING_KEY_IS(2)) {
        NsAveragePoolingGrad::AveragePoolingGradFloatNoOverlap op;
        op.Init(orig_input_shape, grad_output, grad_input, tilingData);
        op.Process();
        return;
    }

    NsAveragePoolingGrad::AveragePoolingGrad<DTYPE_GRAD_OUTPUT> op;
    op.Init(grad_output, grad_input, &tilingData);
    op.Process();
}
