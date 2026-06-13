/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NN_ADD_LAYER_NORM_WEAK_SYMBOLS_H
#define NN_ADD_LAYER_NORM_WEAK_SYMBOLS_H

#include "version/ge-compiler_version.h"

#if GE_COMPILER_VERSION_NUM >= 9010000
namespace ge {
class MatchResult;
namespace fusion {
class __attribute__((visibility("default"))) InferShapeUtil {
public:
    static Status InferShape(const Graph &replacement_graph, const MatchResult &match_result) __attribute__((weak));
};
} // namespace fusion
} // namespace ge
#endif


#endif // NN_ADD_LAYER_NORM_WEAK_SYMBOLS_H
