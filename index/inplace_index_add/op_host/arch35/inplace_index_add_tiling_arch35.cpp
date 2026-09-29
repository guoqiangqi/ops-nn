/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file inplace_index_add_tiling_arch35.cpp
 * \brief
 */

#include "inplace_index_add_tiling_arch35.h"
#include "op_host/tiling_templates_registry.h"
#include "op_tiling/arch92/inplace_index_add_dma_tiling.h"

namespace optiling {
ge::graphStatus InplaceIndexAddTilingForAscendC(gert::TilingContext* context)
{
    // Ascend 960DT (arch92) 优先使用独立DMA tiling实现，不支持当前场景时回退arch35通用tiling模板
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        if (ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9201) {
            InplaceIndexAddDmaTiling dmaTiling(context);
            auto ret = dmaTiling.DoTiling();
            if (ret != ge::GRAPH_PARAM_INVALID) {
                return ret;
            }
        }
    }
    return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}
} // namespace optiling
