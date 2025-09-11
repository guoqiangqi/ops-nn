/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file inplace_scatter_add.cpp
 * \brief
 */

#include "kernel_operator.h"
#include "inplace_scatter_add_big_tail.h"
#include "inplace_scatter_add_small_tail.h"

extern "C" __global__ __aicore__ void inplace_scatter_add(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR var_ref, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    AscendC::TPipe tpipe;

#if (defined(DTYPE_VAR) && defined(DTYPE_INDICES))
    if (TILING_KEY_IS(0)) {
        InplaceScatterAddNS::SmallTailOp<DTYPE_VAR, DTYPE_INDICES> op;
        op.Init(var, indices, updates, &tiling_data, &tpipe);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        InplaceScatterAddNS::BigTailOp<DTYPE_VAR, DTYPE_INDICES> op;
        op.Init(var, indices, updates, &tiling_data, &tpipe);
        op.Process();
    }
#endif
}