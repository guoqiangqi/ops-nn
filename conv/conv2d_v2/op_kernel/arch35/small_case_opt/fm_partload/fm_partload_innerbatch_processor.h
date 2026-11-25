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
 * FmPartloadInnerBatchProcessor: fold variant of the FM-partload strategy.
 *
 * FM-partload keeps the weight fully resident in L1 and streams the fmap over Cin.
 * With innerBatch > 1 the execution is exactly the weight-partload SPLIT pipeline
 * with a single weight K block: the host sets kBL1 == full K for this key, so the
 * weight-partload processor's K-block loop runs once, while the fmap chunk load,
 * Load3D geometry, per-map/merged Mmad and folded fixpipe are the same folded
 * machinery. Reuse that already-validated innerBatch implementation instead of
 * duplicating the large chunk/Mmad/fixpipe loop here; this file is the FM-partload
 * adaptation point (fold groups over the batch axis, tail-aware) and keeps the
 * choice local to the FM-partload pipeline.
 */
#ifndef FM_PARTLOAD_INNERBATCH_PROCESSOR_H
#define FM_PARTLOAD_INNERBATCH_PROCESSOR_H

#include "../weight_partload/weight_partload_innerbatch_processor.h"

namespace small_conv {

template <typename BlockCtx, typename TilingData, typename Scheme, bool OneBatch, int8_t InnerBatchMode>
struct FmPartloadInnerBatchProcessor
    : WeightPartloadInnerBatchProcessor<BlockCtx, TilingData, Scheme, FmapLoadMode::SPLIT, OneBatch, InnerBatchMode> {};

} // namespace small_conv

#endif // FM_PARTLOAD_INNERBATCH_PROCESSOR_H
