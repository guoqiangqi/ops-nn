/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file inplace_index_add_arch92_common.h
 * \brief Ascend 960DT (arch92) kernel公共定义，独立于arch35的inplace_index_add_common.h
 */

#ifndef INPLACE_INDEX_ADD_ARCH92_COMMON_H_
#define INPLACE_INDEX_ADD_ARCH92_COMMON_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "../inc/load_store_utils.h"

namespace InplaceIndexAdd {
using namespace AscendC;

constexpr int64_t DOUBLE_BUFFER = 2;
constexpr uint64_t UB_AGLIN_VALUE = 32;

template <typename T>
struct MulsSelType {
    using type = typename std::conditional<
        IsSameType<T, int8_t>::value, half,
        typename std::conditional<IsSameType<T, uint8_t>::value, half,
                                  typename std::conditional<IsSameType<T, bool>::value, int32_t, T>::type>::type>::type;
};
} // namespace InplaceIndexAdd
#endif // INPLACE_INDEX_ADD_ARCH92_COMMON_H_
