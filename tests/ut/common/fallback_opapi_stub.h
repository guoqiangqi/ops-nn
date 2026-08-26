/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_TESTS_UT_COMMON_FALLBACK_OPAPI_STUB_H_
#define OPS_NN_TESTS_UT_COMMON_FALLBACK_OPAPI_STUB_H_

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace fallback_opapi_stub {

struct TensorInfo {
    const void* data = nullptr;
    std::vector<int64_t> viewDims;
    std::vector<int64_t> strides;
};

struct CallRecord {
    std::string api;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::unordered_map<std::string, int64_t> intArgs;
    std::unordered_map<std::string, bool> boolArgs;
    void* workspace = nullptr;
    uint64_t workspaceSize = 0;
    void* stream = nullptr;
    int createCount = 0;
    int destroyCount = 0;
};

void Reset();
void SetExecuteStatus(int status);
CallRecord GetCallRecord();

} // namespace fallback_opapi_stub

#endif // OPS_NN_TESTS_UT_COMMON_FALLBACK_OPAPI_STUB_H_
