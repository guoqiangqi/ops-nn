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
 * \file wqbmm_cmct_layout.h
 * \brief wqbmmv2 自研 cmct 风格组件的 layout tag 与 trans 推导。
 *        ASW 场景仅支持 ND 格式，故只保留 RowMajor/ColumnMajor 两个 tag。
 *        逻辑对标 matmul/common/cmct/utils/layout_utils.h，自研实现。
 */
#pragma once

namespace WeightQuantBatchMatmulV2::Arch35::WqbmmCmct {

namespace layout {
struct RowMajor {};    // ND 行主序，不转置
struct ColumnMajor {}; // ND 列主序，转置
} // namespace layout

// layout tag -> 是否转置
template <typename T>
struct TagToTrans;

template <>
struct TagToTrans<layout::RowMajor> {
    static constexpr bool value = false;
};

template <>
struct TagToTrans<layout::ColumnMajor> {
    static constexpr bool value = true;
};

} // namespace WeightQuantBatchMatmulV2::Arch35::WqbmmCmct
