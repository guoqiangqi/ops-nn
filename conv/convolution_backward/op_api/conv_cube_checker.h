/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_CONV_CUBE_MATH_TYPE_CHECKER_H_
#define OP_API_INC_CONV_CUBE_MATH_TYPE_CHECKER_H_

#include "../../common/op_host/op_api/conv_cube_util.h"
#include "opdev/common_types.h"
#include "opdev/op_log.h"

namespace Ops {
namespace NN {
namespace Conv {

bool CheckCubeMathTypeConvBackwardCommon(const op::DataType cubeTensorDtype, int8_t cubeMathType);

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // OP_API_INC_CONV_CUBE_MATH_TYPE_CHECKER_H_