/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../scatter_elements_v2/op_host/arch35/scatter_elements_v2_asc_tiling.h"
#include "../../../scatter_elements_v2/op_host/arch35/scatter_elements_v2_base_tiling.h"

namespace optiling {
REGISTER_TILING_DATA_CLASS(ScatterElements, ScatterElementsV2AscTilingData)
REGISTER_TILING_DATA_CLASS(ScatterElements_3000001, ScatterElementsV2SmallShapeTilingData)
REGISTER_TILING_DATA_CLASS(ScatterElements_3000002, ScatterElementsV2SmallShapeTilingData)
REGISTER_TILING_DATA_CLASS(ScatterElements_3000004, ScatterElementsV2SmallShapeTilingData)
REGISTER_TILING_DATA_CLASS(ScatterElements_3000008, ScatterElementsV2SmallShapeTilingData)
REGISTER_TILING_DATA_CLASS(ScatterElements_3001001, ScatterElementsV2SmallShapeTilingData)
REGISTER_TILING_DATA_CLASS(ScatterElements_3001002, ScatterElementsV2SmallShapeTilingData)
REGISTER_TILING_DATA_CLASS(ScatterElements_3001004, ScatterElementsV2SmallShapeTilingData)
REGISTER_TILING_DATA_CLASS(ScatterElements_3001008, ScatterElementsV2SmallShapeTilingData)

static ge::graphStatus TilingScatterElements(gert::TilingContext* context)
{
    ScatterElementsV2AscTiling tiling(context, true);
    return tiling.DoTiling();
}

IMPL_OP_OPTILING(ScatterElements)
    .Tiling(TilingScatterElements)
    .TilingParse<ScatterElementsV2CompileInfoArch35>(TilingArch35PrepareForScatterElementsV2);
} // namespace optiling
