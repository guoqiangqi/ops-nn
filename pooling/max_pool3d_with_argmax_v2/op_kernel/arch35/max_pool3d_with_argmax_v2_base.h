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
 * \file max_pool3d_with_argmax_v2_base.h
 * \brief
 */

#ifndef MAX_POOL3D_WITH_ARGMAX_V2_BASE_H_
#define MAX_POOL3D_WITH_ARGMAX_V2_BASE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../../../common/op_kernel/arch35/pool_cal_gather_index_common.h"
#include "../../../common/op_kernel/arch35/pool_kernel_micro_common.h"

using namespace AscendC;
using PoolCommon::CalGatterIndex2D;
using PoolCommon::CalGatterIndex3D;
using PoolCommon::CalGatterIndex4D;
using PoolCommon::SetNegInfReg;

#endif // MAX_POOL_WITH_ARGMAX_V3_BASE_H_
