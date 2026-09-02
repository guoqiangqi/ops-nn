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
 * \file pool_pipe_sync.h
 * \brief 池化 kernel 共用的 S/V 流水同步原语。
 */

#ifndef POOL_UTILS_ARCH35_SYNC_POOL_PIPE_SYNC_H_
#define POOL_UTILS_ARCH35_SYNC_POOL_PIPE_SYNC_H_

#include "kernel_operator.h"

namespace PoolUtils {
namespace Sync {

__aicore__ inline void PIPE_S_V()
{
    event_t eventIDSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V));
    AscendC::SetFlag<AscendC::HardEvent::S_V>(eventIDSToV);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(eventIDSToV);
}

__aicore__ inline void PIPE_V_S()
{
    event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S));
    AscendC::SetFlag<AscendC::HardEvent::V_S>(eventIDVToS);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(eventIDVToS);
}

} // namespace Sync
} // namespace PoolUtils

#endif // POOL_UTILS_ARCH35_SYNC_POOL_PIPE_SYNC_H_
