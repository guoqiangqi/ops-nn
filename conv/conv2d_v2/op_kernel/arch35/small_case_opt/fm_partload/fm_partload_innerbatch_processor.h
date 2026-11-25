/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * FmPartloadInnerBatchProcessor: FM-partload binding of the shared
 * BaseInnerBatchProcessor fold flow. FM-partload keeps the weight fully resident
 * and streams the fmap over Cin, which is exactly the weight-partload SPLIT model
 * with a single weight K block (the host sets kBL1 == full K); the fold flow is
 * therefore the shared BaseInnerBatchProcessor over that base processor.
 */
#ifndef FM_PARTLOAD_INNERBATCH_PROCESSOR_H
#define FM_PARTLOAD_INNERBATCH_PROCESSOR_H

#include "../weight_partload/weight_partload_processor.h"

namespace small_conv {

template <typename BlockCtx, typename TilingData, typename Scheme, bool OneBatch, int8_t InnerBatchMode>
struct FmPartloadInnerBatchProcessor
    : BaseInnerBatchProcessor<
          WeightPartloadProcessor<BlockCtx, TilingData, Scheme, FmapLoadMode::SPLIT, OneBatch, InnerBatchMode>,
          BlockCtx, TilingData, Scheme, InnerBatchMode> {};

} // namespace small_conv

#endif // FM_PARTLOAD_INNERBATCH_PROCESSOR_H
