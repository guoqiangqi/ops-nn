/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef INPLACE_INDEX_ADD_WITH_SORTED_ERROR_H
#define INPLACE_INDEX_ADD_WITH_SORTED_ERROR_H
#include <string>
#include <vector>
#include "log/log.h"

namespace InplaceIndexAddWithSortedError {
inline void ReportExecution(const char* code, const char* function, const std::string& reason)
{
    const std::string detail = std::string(function) + ": " + reason;
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {"InplaceIndexAddWithSorted", detail.c_str()};
    OP_LOGE_WITHOUT_REPORT("InplaceIndexAddWithSorted", "%s", detail.c_str());
    REPORT_PREDEFINED_ERR_MSG(code, keys, values);
}
} // namespace InplaceIndexAddWithSortedError
#endif
