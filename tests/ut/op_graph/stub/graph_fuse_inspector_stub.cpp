/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "version/ge-compiler_version.h"
#if GE_COMPILER_VERSION_NUM >= 90100000
#include "ge/fusion/graph_fuse_inspector_utils.h"

namespace ge {
namespace fusion {
bool GraphFuseInspectorUtils::CanFuse(const std::vector<GNode> &nodes_before_fuse, AscendString &failed_reason)
{
    (void)nodes_before_fuse;
    (void)failed_reason;
    return true;
}

Status GraphFuseInspectorUtils::ReportFuse(const std::vector<GNode> &nodes_before_fuse,
                                           const std::vector<GNode> &nodes_after_fuse,
                                           CustomPassContext &ctx)
{
    (void)nodes_before_fuse;
    (void)nodes_after_fuse;
    (void)ctx;
    return SUCCESS;
}
}  // namespace fusion
}  // namespace ge
#endif
