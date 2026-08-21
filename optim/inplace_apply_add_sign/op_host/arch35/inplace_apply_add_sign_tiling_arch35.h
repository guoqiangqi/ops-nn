/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file inplace_apply_add_sign_tiling_arch35.h
 * \brief inplace_apply_add_sign_tiling_arch35 head file
 */
#ifndef INPLACE_APPLY_ADD_SIGN_TILING_ARCH35_H
#define INPLACE_APPLY_ADD_SIGN_TILING_ARCH35_H

namespace optiling {

/**
 * TilingFunc: the tiling callback invoked by the CANN framework before kernel launch.
 *
 * Parameters:
 *   context — [in/out] tiling context providing input shapes, dtypes, and
 *             accepting the computed InplaceApplyAddSignTilingData.
 *
 * Returns:
 *   ge::GRAPH_SUCCESS on success.
 *
 * Side effects:
 *   - Reads input tensor metadata from context.
 *   - Computes totalLength, blockLength, tileLength, numBlocks.
 *   - Writes these values into InplaceApplyAddSignTilingData via context->GetTilingData.
 *   - Sets the block dimension via context->SetBlockDim.
 *   - Optionally sets workspace sizes via context->GetWorkspaceSizes.
 */
ge::graphStatus TilingForInplaceApplyAddSign(gert::TilingContext* context);

} // namespace optiling

#endif
