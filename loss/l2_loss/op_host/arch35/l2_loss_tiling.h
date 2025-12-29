/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file l2_loss_tiling.h
 * \brief
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_L2_LOSS_TILING_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_L2_LOSS_TILING_H

#include "atvoss/reduce/reduce_tiling.h"

using namespace Ops::Base;
namespace optiling
{
struct L2LossTilingKey {
    ReduceTilingKey ReduceTiling;
};
} // namespace optiling
#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_L2_LOSS_TILING_H