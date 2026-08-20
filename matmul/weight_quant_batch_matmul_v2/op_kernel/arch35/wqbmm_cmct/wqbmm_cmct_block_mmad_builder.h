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
 * \file wqbmm_cmct_block_mmad_builder.h
 * \brief wqbmmv2 自研 cmct 风格组件的类型胶水：layout tag -> trans，组装 MatmulType 等价物
 *        （WqbmmTensorType，携带数据类型与转置标记），导出 BlockMmadOp。
 *        逻辑对标 matmul/common/cmct/block/block_mmad_builder.h，仅保留本路径一种组装方式。
 */
#pragma once

#include "wqbmm_cmct_utils.h"
#include "wqbmm_cmct_layout.h"
#include "wqbmm_cmct_block_mmad.h"

namespace WeightQuantBatchMatmulV2::Arch35::WqbmmCmct {

// MatmulType 等价物：数据类型 + 转置标记（ASW 仅 ND 格式，format 恒为 ND，不再携带）
template <class T_, bool IsTrans_>
struct WqbmmTensorType {
    using T = T_;
    static constexpr bool isTrans = IsTrans_;
};

template <class AType_, class LayoutA_, class BType_, class LayoutB_, class CType_, class LayoutC_, class BiasType_,
          class LayoutBias_, class L1TileShape_, class L0TileShape_, class BlockScheduler_, class DispatchPolicy_>
class WqbmmBlockMmadBuilder {
public:
    using AType = AType_;
    using BType = BType_;
    using CType = CType_;
    using BiasType = BiasType_;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using LayoutA = LayoutA_;
    using LayoutB = LayoutB_;
    using LayoutC = LayoutC_;
    using DispatchPolicy = DispatchPolicy_;
    // trans 由 layout tag 推导
    static constexpr bool transA = TagToTrans<LayoutA>::value;
    static constexpr bool transB = TagToTrans<LayoutB>::value;

    using ATensorType = WqbmmTensorType<AType, transA>;
    using BTensorType = WqbmmTensorType<BType, transB>;
    using CTensorType = WqbmmTensorType<CType, false>;
    using BiasTensorType = WqbmmTensorType<BiasType, false>;

    using BlockMmadOp = WqbmmBlockMmad<DispatchPolicy, L1TileShape, L0TileShape, ATensorType, BTensorType,
                                       CTensorType, BiasTensorType>;

    // GM 地址参数
    struct Arguments {
        GM_ADDR aGM{nullptr};
        GM_ADDR bGM{nullptr};
        GM_ADDR cGM{nullptr};
        GM_ADDR biasGM{nullptr};
        GM_ADDR scaleGM{nullptr}; // antiquantScale：per-tensor 指向 8 字节标量，per-channel 指向 uint64 向量
    };
    using Params = Arguments;
};

} // namespace WeightQuantBatchMatmulV2::Arch35::WqbmmCmct
