/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file weight_quant_batch_matmul_v2_basic_block_table.h
 * \brief
 */

#ifndef WEIGHT_QUANT_BATCH_MATMUL_V2_BASIC_BLOCK_TABLE_H
#define WEIGHT_QUANT_BATCH_MATMUL_V2_BASIC_BLOCK_TABLE_H

#include <array>
#include <cstdint>
#include <tuple>

namespace optiling {
// mDim, nDim
using BlockMNComb = std::tuple<int64_t, int64_t>;

constexpr int64_t BITS_16 = 16;
constexpr int64_t BITS_4 = 4;

struct BasicBlock {
    int64_t baseM;
    int64_t baseN;
    int64_t baseK;
    double mte2BW;
    double mte2MinBW;
    double mte2BWRatio;
    double mte2TailBWRatio;
};

struct RowView {
    const BasicBlock* ptr;
    std::size_t len;

    const BasicBlock* begin() const
    {
        return ptr;
    }
    const BasicBlock* end() const
    {
        return ptr + len;
    }

    const BasicBlock& operator[](std::size_t i) const
    {
        return ptr[i];
    }
    std::size_t size() const
    {
        return len;
    }
};

class WeightQuantBatchMatmulV2BasicBlockTable {
public:
    static const std::array<RowView, 6>& GetBasicBlockTable(int64_t aDtypeBits, int64_t bDtypeBits)
    {
        if (aDtypeBits == BITS_16 && bDtypeBits == BITS_4) {
            return A16W4_ROW_VIEWS;
        }
        return A16W8_ROW_VIEWS;
    }
private:
    // 共1288种基本块组合
    static const std::array<BasicBlock, 1288> A16W4_BASIC_BLOCK_TABLE_V100;
    // 每种m,n核数配置下的累加组合数为0, 150, 443, 749, 1013, 1204, 1288
    static constexpr std::array<std::size_t, 7> A16W4_ROW_OFFSET = {{0, 150, 443, 749, 1013, 1204, 1288}};
    // 总共6种分核组合
    static constexpr std::array<RowView, 6> A16W4_ROW_VIEWS = {{
        RowView{&A16W4_BASIC_BLOCK_TABLE_V100[A16W4_ROW_OFFSET[0]], A16W4_ROW_OFFSET[1] - A16W4_ROW_OFFSET[0]},
        RowView{&A16W4_BASIC_BLOCK_TABLE_V100[A16W4_ROW_OFFSET[1]], A16W4_ROW_OFFSET[2] - A16W4_ROW_OFFSET[1]},
        RowView{&A16W4_BASIC_BLOCK_TABLE_V100[A16W4_ROW_OFFSET[2]], A16W4_ROW_OFFSET[3] - A16W4_ROW_OFFSET[2]},
        RowView{&A16W4_BASIC_BLOCK_TABLE_V100[A16W4_ROW_OFFSET[3]], A16W4_ROW_OFFSET[4] - A16W4_ROW_OFFSET[3]},
        RowView{&A16W4_BASIC_BLOCK_TABLE_V100[A16W4_ROW_OFFSET[4]], A16W4_ROW_OFFSET[5] - A16W4_ROW_OFFSET[4]},
        RowView{&A16W4_BASIC_BLOCK_TABLE_V100[A16W4_ROW_OFFSET[5]], A16W4_ROW_OFFSET[6] - A16W4_ROW_OFFSET[5]},
    }};
    // 共767种基本块组合
    static const std::array<BasicBlock, 767> A16W8_BASIC_BLOCK_TABLE_V100;
    // 每种m,n核数配置下的累加组合数为0, 75, 251, 453, 628, 738, 767
    static constexpr std::array<std::size_t, 7> A16W8_ROW_OFFSET = {{0, 75, 251, 453, 628, 738, 767}};
    // 总共6种分核组合
    static constexpr std::array<RowView, 6> A16W8_ROW_VIEWS = {{
        RowView{&A16W8_BASIC_BLOCK_TABLE_V100[A16W8_ROW_OFFSET[0]], A16W8_ROW_OFFSET[1] - A16W8_ROW_OFFSET[0]},
        RowView{&A16W8_BASIC_BLOCK_TABLE_V100[A16W8_ROW_OFFSET[1]], A16W8_ROW_OFFSET[2] - A16W8_ROW_OFFSET[1]},
        RowView{&A16W8_BASIC_BLOCK_TABLE_V100[A16W8_ROW_OFFSET[2]], A16W8_ROW_OFFSET[3] - A16W8_ROW_OFFSET[2]},
        RowView{&A16W8_BASIC_BLOCK_TABLE_V100[A16W8_ROW_OFFSET[3]], A16W8_ROW_OFFSET[4] - A16W8_ROW_OFFSET[3]},
        RowView{&A16W8_BASIC_BLOCK_TABLE_V100[A16W8_ROW_OFFSET[4]], A16W8_ROW_OFFSET[5] - A16W8_ROW_OFFSET[4]},
        RowView{&A16W8_BASIC_BLOCK_TABLE_V100[A16W8_ROW_OFFSET[5]], A16W8_ROW_OFFSET[6] - A16W8_ROW_OFFSET[5]},
    }};
};

} // namespace optiling

#endif // WEIGHT_QUANT_BATCH_MATMUL_V2_BASIC_BLOCK_TABLE_H