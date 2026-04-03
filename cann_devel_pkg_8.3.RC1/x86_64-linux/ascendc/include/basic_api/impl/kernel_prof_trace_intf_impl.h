/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_prof_trace_intf_impl.h
 * \brief
 */
#ifndef ASCENDC_KERNEL_PROF_TRACE_INTERFACE_IMPL_H
#define ASCENDC_KERNEL_PROF_TRACE_INTERFACE_IMPL_H
#include "kernel_prof_trace.h"

namespace AscendC {
__aicore__ inline void MetricsProfStart()
{
    ProfStartImpl();
}

__aicore__ inline void MetricsProfStop()
{
    ProfStopImpl();
}

#if defined(__DAV_C310__) || defined(__DAV_310R6__)
template<pipe_t pipe, uint16_t index>
__aicore__ inline void MarkStamp()
{
    MarkStampImpl<pipe, index>();
}
#endif
} // namespace AscendC
#endif // ASCENDC_KERNEL_PROF_TRACE_INTERFACE_IMPL_H