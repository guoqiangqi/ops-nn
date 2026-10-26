/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_TEST_E9_CONTEXT_FAULT_H_
#define OPS_NN_TEST_E9_CONTEXT_FAULT_H_

#include <cstddef>
#include "exe_graph/runtime/kernel_context.h"

namespace e9::test {
// SDK builders require complete IO. Inject absent runtime data only after Build succeeds.
template <typename Context>
bool ClearInput(Context* context, size_t index)
{
    auto* chain = reinterpret_cast<gert::KernelContext*>(context)->MutableInput(index);
    if (chain == nullptr) {
        return false;
    }
    chain->Set(nullptr, nullptr);
    return true;
}

template <typename Context>
bool ClearOutput(Context* context, size_t index)
{
    auto* chain = reinterpret_cast<gert::KernelContext*>(context)->GetOutput(index);
    if (chain == nullptr) {
        return false;
    }
    chain->Set(nullptr, nullptr);
    return true;
}
} // namespace e9::test
#endif
