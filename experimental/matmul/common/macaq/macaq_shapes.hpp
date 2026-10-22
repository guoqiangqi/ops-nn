/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file macaq_shapes.hpp
 * \brief The (K, N) pairs this build instantiates.
 *
 * K and N are compile-time in this kernel -- L1 slab widths, the fp4 column
 * split and the scale layout are all derived from them -- so one binary can
 * only serve the shapes it was built for. These 24 pairs are every distinct
 * (K, N) across the FFN projections of the 16 models in the reference table;
 * an unlisted shape is REJECTED by the host rather than silently mis-served.
 */
#ifndef MACAQ_COMMON_MACAQ_SHAPES_HPP
#define MACAQ_COMMON_MACAQ_SHAPES_HPP

namespace ascend_ops {
namespace MacaqCommon {

struct MacaqShape {
    unsigned k;
    unsigned n;
};

// clang-format off
constexpr MacaqShape MACAQ_SHAPES[] = {
    {   512,   2048},
    {   768,   2560},
    {  1280,   4096},
    {  1536,   2048},
    {  2048,   1024},
    {  2048,   3072},
    {  2048,   4096},
    {  2048,   6144},
    {  2048,   7168},
    {  2048,   8192},
    {  2048,  12288},
    {  2560,   1280},
    {  3072,   7168},
    {  4096,   2560},
    {  4096,   4096},
    {  4096,  24576},
    {  5120,  34816},
    {  6144,   2048},
    {  6144,   4096},
    {  7168,   4096},
    {  7168,   6144},
    {  8192,   4096},
    { 12288,   4096},
    { 17408,   5120},
};
// clang-format on
constexpr unsigned MACAQ_SHAPE_COUNT = sizeof(MACAQ_SHAPES) / sizeof(MACAQ_SHAPES[0]);

} // namespace MacaqCommon
} // namespace ascend_ops
#endif // MACAQ_COMMON_MACAQ_SHAPES_HPP
