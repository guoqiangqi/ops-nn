/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef ARCH35_CATLASS_KERNEL_KERNEL_UTILS_H
#define ARCH35_CATLASS_KERNEL_KERNEL_UTILS_H

#include "../utils/device_utils.h"

namespace WeightQuantBatchMatmulV2::Arch35::Catlass {
namespace detail {
template <typename Tuple, size_t... I>
DEVICE auto CreatePipelineTuple(AscendC::Std::index_sequence<I...>)
{
    return AscendC::Std::make_tuple(typename AscendC::Std::tuple_element<I, Tuple>::type{}...);
}
} // namespace detail

template <typename Tuple>
DEVICE auto CreatePipelineTuple()
{
    return detail::CreatePipelineTuple<Tuple>(
        AscendC::Std::make_index_sequence<AscendC::Std::tuple_size<Tuple>::value>{});
}

template <typename Tuple>
DEVICE auto CreatePipelineStateTuple()
{
    return detail::CreatePipelineTuple<Tuple>(
        AscendC::Std::make_index_sequence<AscendC::Std::tuple_size<Tuple>::value>{});
}
} // namespace WeightQuantBatchMatmulV2::Arch35::Catlass
#endif