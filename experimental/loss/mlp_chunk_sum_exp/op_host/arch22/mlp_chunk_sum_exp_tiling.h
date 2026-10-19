/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _MLP_CHUNK_SUM_EXP_TILING_H_
#define _MLP_CHUNK_SUM_EXP_TILING_H_

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MlpChunkSumExpTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batchSeqLen);      // batch * seq_len
TILING_DATA_FIELD_DEF(uint32_t, chunkNum);         // chunk_num (现在是输入参数)
TILING_DATA_FIELD_DEF(uint32_t, vocabSplitNum);    // 每个chunk的vocab大小 (vocabSize / chunkNum)
TILING_DATA_FIELD_DEF(uint32_t, redCountPerLoop);  // 每次循环处理的元素数量
TILING_DATA_FIELD_DEF(uint32_t, redCountTailLoop); // 尾部循环处理的元素数量
TILING_DATA_FIELD_DEF(uint32_t, redTmpSize);       // reduce操作的临时buffer大小
TILING_DATA_FIELD_DEF(uint32_t, innerLoop);        // 每个chunk内vocab维度的loop count
TILING_DATA_FIELD_DEF(uint32_t, outerLoop);        // chunk_num维度的循环次数 (==chunkNum)
TILING_DATA_FIELD_DEF(uint32_t, vocabSize);        // total vocab
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MlpChunkSumExp, MlpChunkSumExpTilingData)
} // namespace optiling

#endif // _MLP_CHUNK_SUM_EXP_TILING_H_
