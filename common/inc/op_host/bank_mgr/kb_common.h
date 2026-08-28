/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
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
#ifndef RUNTIME_KB_COMMON_UTILS_KB_COMMON_H_
#define RUNTIME_KB_COMMON_UTILS_KB_COMMON_H_
#include <memory>
#include "kb_log.h"

namespace RuntimeKb {
template <typename T, typename... Args>
inline std::shared_ptr<T> MakeShared(Args&&... args)
{
    try {
        return std::make_shared<T>(std::forward<Args>(args)...);
    } catch (const std::bad_alloc&) {
        CANNKB_LOGE("Make shared failed");
        return nullptr;
    }
    return nullptr;
}

#define RTKB_CHECK(cond, logFunc, returnExpr) \
    do {                                      \
        if ((cond)) {                         \
            logFunc;                          \
            returnExpr;                       \
        }                                     \
    } while (false)
} // namespace RuntimeKb
#endif
