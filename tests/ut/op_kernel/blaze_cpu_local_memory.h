/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "kernel_operator.h"
// Install the CPU overloads before other Tensor API headers bind make_mem_ptr.
// Map device-local offsets into the simulator buffer for each memory space.
#include "tensor_api/tensor/tensor_interface.h"
#include "tensor_api/tensor/pointer.h"
namespace asc::te {
template <typename Location>
inline uint8_t* CpuLocalMemoryBase()
{
    auto& buffers = AscendC::ConstDefiner::Instance();
    if constexpr (Std::is_same_v<Location, location::l0scalea>) {
        return buffers.cpuL0AMx;
    } else if constexpr (Std::is_same_v<Location, location::l0scaleb>) {
        return buffers.cpuL0BMx;
    } else {
        constexpr auto hardware = [] {
            if constexpr (Std::is_same_v<Location, location::l1>)
                return AscendC::Hardware::L1;
            else if constexpr (Std::is_same_v<Location, location::l0a>)
                return AscendC::Hardware::L0A;
            else if constexpr (Std::is_same_v<Location, location::l0b>)
                return AscendC::Hardware::L0B;
            else if constexpr (Std::is_same_v<Location, location::l0c>)
                return AscendC::Hardware::L0C;
            else if constexpr (Std::is_same_v<Location, location::bias>)
                return AscendC::Hardware::BIAS;
            else if constexpr (Std::is_same_v<Location, location::fixbuf>)
                return AscendC::Hardware::FIXBUF;
            else {
                static_assert(Std::is_same_v<Location, location::ub>, "Unsupported CPU memory space");
                return AscendC::Hardware::UB;
            }
        }();
        return buffers.GetHardwareBaseAddr(hardware);
    }
}

template <typename Location, typename DataType = uint16_t>
inline auto make_mem_ptr(uint64_t offset)
{
    using pointer = typename location_attr<DataType>::location_map::template get<Location>;
    if constexpr (Std::is_same_v<Location, location::gm>) {
        return make_location_mem_ptr<Location>(reinterpret_cast<pointer>(offset));
    } else {
        return make_location_mem_ptr<Location>(reinterpret_cast<pointer>(CpuLocalMemoryBase<Location>() + offset));
    }
}

template <typename Location, typename DataType = uint16_t>
inline auto make_mem_ptr(uint32_t offset)
{
    return make_mem_ptr<Location, DataType>(static_cast<uint64_t>(offset));
}
} // namespace asc::te
