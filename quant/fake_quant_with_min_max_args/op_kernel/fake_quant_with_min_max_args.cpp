/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

#include "arch35/fake_quant_with_min_max_args.h"

template <typename D_T_X, int BUFFER_MODE>
__global__ __aicore__ void fake_quant_with_min_max_args(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(FakeQuantWithMinMaxArgsTilingData);
    GET_TILING_DATA_WITH_STRUCT(FakeQuantWithMinMaxArgsTilingData, tilingData, tiling);
    NsFakeQuantWithMinMaxArgs::FakeQuantWithMinMaxArgs<D_T_X, BUFFER_MODE> op;
    op.Init(x, y, &tilingData);
    op.Process();
}
