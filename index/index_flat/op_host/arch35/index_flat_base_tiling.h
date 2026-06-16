/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_flat_base_tiling.h
 * \brief
 */
#ifndef INDEX_FLAT_BASE_TILING_H
#define INDEX_FLAT_BASE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
struct IndexFlatCompileInfoArch35 {
  int32_t totalCoreNum = 0;
  uint64_t ubSizePlatForm = 0;
  uint32_t workspaceSize = 0;
};
}
#endif // INDEX_FLAT_BASE_TILING_H
