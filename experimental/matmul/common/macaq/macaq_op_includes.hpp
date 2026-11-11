/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MACAQ_COMMON_OP_INCLUDES_HPP
#define MACAQ_COMMON_OP_INCLUDES_HPP

#include <cmath>
#include <cstdint>

#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>

#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/DeviceUtils.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#include "kernel_operator.h"

// The MACAQ kernels address UB through vector registers rather than the
// memory-base path, so REGISTER_BASE must be set before pto-inst.hpp is first
// seen -- and it must be seen at GLOBAL scope, or its types land inside
// whatever namespace the op opened.
#ifndef REGISTER_BASE
#define REGISTER_BASE
#endif
#include <pto/pto-inst.hpp>
#include <pto/common/constants.hpp>
#include <pto/common/pto_tile.hpp>

#endif // MACAQ_COMMON_OP_INCLUDES_HPP
