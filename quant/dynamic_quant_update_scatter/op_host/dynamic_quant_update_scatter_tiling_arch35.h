/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file dynamic_quant_update_scatter_tiling_arch35.h
 * \brief DynamicQuantUpdateScatter regbase (arch35 / Ascend950) tiling entry declaration.
 *
 * arch35 走 regbase 出包路径:主 tiling(A2)在 isRegbase 时转发到本自由函数。计算算法
 * 与 A2 完全一致(策略选择 + 分核),仅出包路径改为 GetTilingData<POD>() 直写裸 buffer。
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_DYNAMIC_QUANT_UPDATE_SCATTER_TILING_ARCH35_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_DYNAMIC_QUANT_UPDATE_SCATTER_TILING_ARCH35_H

#include "register/op_impl_registry.h"
#include "../op_kernel/arch35/dynamic_quant_update_scatter_tiling_data.h"

namespace optiling {
ge::graphStatus Tiling4DynamicQuantUpdateScatterRegbase(gert::TilingContext* context);
} // namespace optiling
#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_DYNAMIC_QUANT_UPDATE_SCATTER_TILING_ARCH35_H
