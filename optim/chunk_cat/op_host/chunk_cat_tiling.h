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
 * \file transpose_v2_tiling.h
 * \brief
 */

#ifndef TRANSPOSE_V2_TILING_H
#define TRANSPOSE_V2_TILING_H

#include "log/log.h"
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "platform/platform_ascendc.h"

namespace optiling {
constexpr uint64_t BLOCK_SIZE = 32;
constexpr uint64_t TRANS_BLOCK = 16;
constexpr uint64_t NO_TRANS_KEY = 1000000;
constexpr uint64_t TYPE_KEY = 10;
constexpr uint64_t LIMIT_H = 128;
constexpr uint64_t LIMIT_W = 128;
constexpr uint64_t BUFFER_NUM = 4;
constexpr uint64_t COPY_KEY = 1;
constexpr uint64_t PERM_KEY = 100;

BEGIN_TILING_DATA_DEF(ChunkCatTilingData)
  TILING_DATA_FIELD_DEF(int64_t, dim);
  TILING_DATA_FIELD_DEF(int64_t, numChunk);
  TILING_DATA_FIELD_DEF(int64_t, outputRow);
  TILING_DATA_FIELD_DEF(int64_t, outputCol);
  TILING_DATA_FIELD_DEF(int64_t, blockRowFactor);
  TILING_DATA_FIELD_DEF(int64_t, blockColFactor);
  TILING_DATA_FIELD_DEF(int64_t, tailBlockRowFactor);
  TILING_DATA_FIELD_DEF(int64_t, tailBlockColFactor);
  TILING_DATA_FIELD_DEF(int64_t, ubRowFactor);
  TILING_DATA_FIELD_DEF(int64_t, ubColFactor);

  TILING_DATA_FIELD_DEF(int64_t, inputNum);
  TILING_DATA_FIELD_DEF(int64_t, inUbSize);
  TILING_DATA_FIELD_DEF(int64_t, outUbSize);
  TILING_DATA_FIELD_DEF(int64_t, blockRowNum);
  TILING_DATA_FIELD_DEF(int64_t, blockColNum);
  TILING_DATA_FIELD_DEF(bool, isAllAlign);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ChunkCat, ChunkCatTilingData);

struct Tiling4ChunkCatCompileInfo {
    uint32_t coreNum;
    uint64_t ubSizePlatForm;
    uint32_t sysWorkspaceSize;
};
} // namespace optiling
#endif
