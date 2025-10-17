/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hard_swish_grad_v2_a2.h
 * \brief hard_swish_grad_v2_a2 head file
 */
#ifndef HARD_SWISH_GRAD_V2_A2_H
#define HARD_SWISH_GRAD_V2_A2_H

#include <type_traits>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "hard_swish_grad_v2_base.h"

namespace HardSwishGradV2 {

using namespace AscendC;

template <typename T>
class HardSwishGradV2A2 : public HardSwishGradV2Base<T>{
public:
    __aicore__ inline HardSwishGradV2A2(){};
};
}// namespace HardSwishGradV2
#endif