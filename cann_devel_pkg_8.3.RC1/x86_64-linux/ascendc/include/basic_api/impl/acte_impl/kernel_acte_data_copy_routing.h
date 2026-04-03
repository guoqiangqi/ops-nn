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
 * \file kernel_acte_data_copy_routing.h
 * \brief
 */
#ifndef IMPL_AICORE_ACTE_API_KERNEL_ACTE_DATA_COPY_ROUTING_H
#define IMPL_AICORE_ACTE_API_KERNEL_ACTE_DATA_COPY_ROUTING_H

#include "kernel_acte_data_copy_two_dim_3101_gm_l1.h"

namespace AscendC {
namespace ACTE {

class DataCopyIgnore {
public:
    template <typename T, typename U, const DataCopyConfig& config>
    __aicore__ inline void Run(const T& dst, const U& src) {}
};

template <TPosition dstTPos, TPosition srcTpos, uint32_t Version, size_t dimension>
struct DataCopyTensor2Tensor {
    using type = DataCopyIgnore;
};

template <>
struct DataCopyTensor2Tensor<TPosition::A1, TPosition::GM, ArchVersion::V3101, TWO_DIM_DATA> {
    using type = DataCopyTwoDim3101GM2L1;
};

template <>
struct DataCopyTensor2Tensor<TPosition::B1, TPosition::GM, ArchVersion::V3101, TWO_DIM_DATA> {
    using type = DataCopyTwoDim3101GM2L1;
};

} // namespace ACTE
} // namespace AscendC

#endif // IMPL_AICORE_ACTE_API_KERNEL_ACTE_DATA_COPY_ROUTING_H