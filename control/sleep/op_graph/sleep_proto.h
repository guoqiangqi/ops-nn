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
 * \file sleep_proto.h
 * \brief
 */
#ifndef SLEEP_PROTO_H_
#define SLEEP_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/operator.h"

namespace ge {

/**
*@brief Submits a device-side hardware clock-based spin-delay on the current stream. \n

*@par Attributes:
*@li cycles: A required int64 attribute. The number of AI Core hardware clock cycles
*            (SYS_CNT ticks) to wait. The AI Core clock runs at freq = 1650 MHz,
*            so expected wall time = cycles / 1.65e9 seconds. \n

*@par Third-party framework compatibility
*Compatible with the PyTorch operator torch.cuda._sleep.
*/
REG_OP(Sleep)
    .ATTR(cycles, Int, 0)
    .OP_END_FACTORY_REG(Sleep)

} // namespace ge
#endif // SLEEP_PROTO_H_
