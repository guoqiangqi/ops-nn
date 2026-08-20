/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file wqbmm_cmct_policy.h
 * \brief wqbmmv2 自研 cmct 风格组件的调度器标签与编译期 policy。
 *        逻辑对标 matmul/common/cmct/block/block_scheduler_policy.h 与 policy/dispatch_policy.h，
 *        仅保留 ASW 非全载一种调度标签，policy 携带 AntiQuantMode 编译期配置。
 */
#pragma once

#include "wqbmm_cmct_utils.h"
#include "wqbmm_cmct_layout.h"

namespace WeightQuantBatchMatmulV2::Arch35::WqbmmCmct {

// ASW 滑窗调度器标签（空 tag，tag dispatch 用；ASW 场景只有非全载一种）
struct WqbmmAswtScheduler {
    static constexpr uint64_t FULL_LOAD_MODE = 0;
};

// 编译期 policy：携带 antiquant 模式等编译期配置
template <class SingleCoreShape = AscendC::Shape<_0, _0, _0, _0>,
          WqbmmAntiQuantMode ANTIQUANT_MODE = WqbmmAntiQuantMode::PER_TENSOR>
struct WqbmmMatmulWithoutQuePolicy {
    using SingleShape = SingleCoreShape;
    static constexpr uint64_t fullLoadMode = 0; // ASW 仅非全载
    static constexpr WqbmmAntiQuantMode antiQuantMode = ANTIQUANT_MODE;
    static constexpr bool enablePerTensorScale = (ANTIQUANT_MODE == WqbmmAntiQuantMode::PER_TENSOR);
    static constexpr bool enablePerChannelScale = (ANTIQUANT_MODE == WqbmmAntiQuantMode::PER_CHANNEL);
};

// 调度器选择器前向声明（两段式挂钩：kernel 层经此解析到调度器本体）
template <class ProblemShape_, class L1TileShape_, class L0TileShape_, class BlockScheduler_, bool TransA_,
          bool TransB_, typename Enable_ = void>
struct WqbmmBlockSchedulerSelector;

} // namespace WeightQuantBatchMatmulV2::Arch35::WqbmmCmct
