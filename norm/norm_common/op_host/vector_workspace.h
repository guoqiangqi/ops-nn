/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_VECTOR_WORKSPACE_H
#define OPS_NN_VECTOR_WORKSPACE_H

#include "platform/soc_spec.h"
#include "exe_graph/runtime/tiling_context.h"
#include "platform/platform_ascendc.h"

namespace Ops::NN {
// The caller must enable ENABLE_CV_COMM_VIA_SSBUF for each supported DAV_3510 vector kernel
// and must not use KFC. Other platforms retain their library workspace reservation.
inline size_t GetVectorSystemWorkspaceSize(gert::TilingContext* context)
{
    const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    return platform.GetCurNpuArch() == NpuArch::DAV_3510
        ? 0 : platform.GetLibApiWorkSpaceSize();
}
} // namespace Ops::NN

#endif // OPS_NN_VECTOR_WORKSPACE_H
