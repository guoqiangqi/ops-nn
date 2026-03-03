/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file leaky_relu_custom_tiling.cpp
 * \brief
 */
// #include "leaky_relu_custom_tiling.h"
#include "register/op_def_registry.h"
#include "leak_relu_custom_tilingdata.h"

// namespace optiling
// {
  const uint32_t BLOCK_DIM = 16;
  static ge::graphStatus TilingFunc(gert::TilingContext *context)
  {

    LeakyReluCustomTilingData tiling;
    const gert::StorageShape *x1_shape = context->GetInputShape(0);
    int32_t total_elems = 1;
    for (int i = 0; i < x1_shape->GetStorageShape().GetDimNum(); i++)
      total_elems *= x1_shape->GetStorageShape().GetDim(i);

    context->SetBlockDim(BLOCK_DIM);

    // Calculate elements per core
    uint32_t elementsPerCore = total_elems / BLOCK_DIM;

    // Tiling strategy
    uint32_t tileSize = 2048;
    uint32_t innerLoops = elementsPerCore / tileSize;

    // Get alpha attribute (first attribute, index 0)
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const float *negativeSlope = attrs->GetAttrPointer<float>(0);

    tiling.set_elementsPerCore(elementsPerCore);
    tiling.set_tileSize(tileSize);
    tiling.set_innerLoops(innerLoops);
    tiling.set_alpha(*negativeSlope);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
  }
  IMPL_OP_OPTILING(LeakyReluCustom).Tiling(TilingFunc);
}