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

#include <vector>
#include "base/err_msg.h"

namespace Ops {
namespace NN {
namespace detail {
inline void ReportRegisteredExecutionError(const char* code, const char* opName, const char* reason)
{
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {opName, reason};
    REPORT_PREDEFINED_ERR_MSG(code, keys, values);
}
} // namespace detail

inline void ReportTilingError(const char* opName, const char* reason)
{
    detail::ReportRegisteredExecutionError("EZ1008", opName, reason);
}

inline void ReportExecutionError(const char* opName, const char* reason)
{
    detail::ReportRegisteredExecutionError("EZ1009", opName, reason);
}

inline void ReportInferShapeError(const char* opName, const char* reason)
{
    detail::ReportRegisteredExecutionError("EZ1014", opName, reason);
}
} // namespace NN
} // namespace Ops
