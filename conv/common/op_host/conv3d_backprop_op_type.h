/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_backprop_op_type.h
 * \brief OpTypeV2 enum for conv3d backprop/transpose operators, decoupled from tbe_tiling_api.h
 */
#ifndef CONV3D_BACKPROP_OP_TYPE_H
#define CONV3D_BACKPROP_OP_TYPE_H

#include <cstdint>

namespace optiling {
enum OpTypeV2 : size_t {
    kConv3DBackpropFilterV2,
    kConv3DBackpropInputV2,
    kConv3DTransposeV2,
    kExtendConvTranspose,
    kExtendConvTransposeV2,
};
} // namespace optiling

#endif // CONV3D_BACKPROP_OP_TYPE_H
