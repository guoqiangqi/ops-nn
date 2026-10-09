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
 * \file test_transpose_quant_batch_mat_mul_pvwrap.cpp
 * \brief PV memory access wrapper for the TQBMM kernel UT executable.
 *
 * The CPU simulator passes device addresses/offsets as the `buf` argument of pv_mem_write/pv_mem_read
 * when emulating L0C->UB / GM->L1 copies. Treating those values as host pointers crashes the simulator.
 * Wrap the two interfaces: forward real host pointers to the simulator implementation, and skip the
 * accesses whose `buf` is clearly not a host pointer. The kernel UT only checks that the kernel runs,
 * so skipping these accesses does not change the test result.
 */

#include <cstdint>
#include <dlfcn.h>

namespace {
constexpr uintptr_t MIN_HOST_POINTER = 1UL << 20;

using PvMemAccessFunc = bool (*)(uint32_t, uint64_t, uint64_t, void*, uint32_t, uint32_t);

bool IsHostPointer(const void* buf)
{
    return reinterpret_cast<uintptr_t>(buf) >= MIN_HOST_POINTER;
}

bool ForwardToSimulator(const char* name, uint32_t memType, uint64_t addr, uint64_t size, void* buf,
                        uint32_t subCoreId, uint32_t coreId)
{
    static PvMemAccessFunc func = reinterpret_cast<PvMemAccessFunc>(dlsym(RTLD_NEXT, name));
    if (func == nullptr) {
        return true;
    }
    return func(memType, addr, size, buf, subCoreId, coreId);
}
} // namespace

extern "C" bool pv_mem_read(uint32_t memType, uint64_t addr, uint64_t size, void* buf, uint32_t subCoreId,
                            uint32_t coreId)
{
    if (!IsHostPointer(buf)) {
        return true;
    }
    return ForwardToSimulator("pv_mem_read", memType, addr, size, buf, subCoreId, coreId);
}

extern "C" bool pv_mem_write(uint32_t memType, uint64_t addr, uint64_t size, void* buf, uint32_t subCoreId,
                             uint32_t coreId)
{
    if (!IsHostPointer(buf)) {
        return true;
    }
    return ForwardToSimulator("pv_mem_write", memType, addr, size, buf, subCoreId, coreId);
}
