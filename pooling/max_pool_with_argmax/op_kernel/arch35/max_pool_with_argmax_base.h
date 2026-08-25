/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool_with_argmax_base.h
 * \brief
 */

#ifndef MAX_POOL_WITH_ARGMAX_BASE_H_
#define MAX_POOL_WITH_ARGMAX_BASE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "pool_utils/arch35/index/pool_gather_index.h"
#include "pool_utils/arch35/max_pool/max_pool_value.h"

using namespace AscendC;
using PoolCommon::DuplicateNegInfReg;
using PoolCommon::GenerateGatherIndex2D;
using PoolCommon::GenerateGatherIndex3D;
using PoolCommon::GenerateGatherIndex4D;

template <typename T>
__aicore__ inline void DuplicateLowestReg(MicroAPI::RegTensor<T>& negInfReg)
{
    PoolCommon::DuplicateNegInfReg<T, true>(negInfReg);
}

#endif // MAX_POOL_WITH_ARGMAX_BASE_H_
