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
 * \file platform.h
 * \brief platform adaptor
 */
#ifndef ADAPTIVE_AVG_POOL2D_GRAD_PLATFORM_H_
#define ADAPTIVE_AVG_POOL2D_GRAD_PLATFORM_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../../../../../common/inc/op_kernel/kernel_utils.h"

namespace AdaptiveAvgPool2dGradOp {
using namespace AscendC;

__aicore__ inline void PIPE_S_V()
{
    event_t eventIDSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIDSToV);
    WaitFlag<HardEvent::S_V>(eventIDSToV);
}

__aicore__ inline void PIPE_V_S()
{
    event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIDVToS);
    WaitFlag<HardEvent::V_S>(eventIDVToS);
}

constexpr uint32_t BUFFER_NUM = 2;

namespace platform {

__aicore__ inline constexpr uint32_t GetUbBlockSize() { return 32U; }

__aicore__ inline constexpr uint32_t GetVRegSize() { return 256U; }

} // namespace platform

} // namespace AdaptiveAvgPool2dGradOp

#endif