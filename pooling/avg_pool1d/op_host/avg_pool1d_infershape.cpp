/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file avg_pool1d_infershape.cpp
 * \brief Shape/Dtype 推导实现
 *
 * 【这个文件的作用】
 * 在图编译阶段（算子真正执行之前），框架需要知道输出张量的 shape（形状）和 dtype（数据类型），
 * 才能提前分配内存。这个文件就是告诉框架：
 *   - 输出的 shape 是什么（根据输入 shape + 属性计算）
 *   - 输出的 dtype 是什么（与输入相同）
 *
 * 【什么时候执行】
 * 不是在 NPU 上执行！是在 CPU 上的图编译阶段执行。
 * 用户构建计算图时，框架调用这里的函数推导输出 shape，然后分配输出内存。
 *
 * 【两个核心函数】
 *   1. InferShapeAvgPool1D — 推导输出的形状（维度大小）
 *   2. InferDataTypeAvgPool1D — 推导输出的数据类型
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include <string>

using namespace ge;

namespace ops {

// ═══════════════════════════════════════════════════════════════
// 常量定义
// ═══════════════════════════════════════════════════════════════

// 输入 x 在输入列表中的索引（第 0 个输入）
constexpr int32_t IDX_X = 0;
// 输出 y 在输出列表中的索引（第 0 个输出）
constexpr int32_t IDX_Y = 0;
// 动态 shape 的"未知维度"标记值（-1 表示这个维度大小运行时才知道）
constexpr int64_t UNKNOWN_DIM = -1;
// 输入维度下限：至少 3 维（如 (N, C, L)），因为池化需要 batch + channel + length
constexpr int64_t MIN_RANK = 3;
// 输入维度上限：ND 格式最多支持 8 维
constexpr int64_t MAX_RANK = 8;
// pads 属性的长度必须为 2（[pad_left, pad_right]）
constexpr size_t PAD_LIST_SIZE = 2;

// ═══════════════════════════════════════════════════════════════
// ComputeLOut — 计算输出长度 L_out
// ═══════════════════════════════════════════════════════════════

/*!
 * \brief 根据输入长度 L 和池化参数，计算输出最后一维的长度 L_out
 *
 * 【这个函数做什么】
 * 假设输入有 5 个数据点（L=5），窗口大小 ksize=2，步长 strides=2，不 padding：
 *   窗口 0: 覆盖 [0,1] → 第 0 个输出
 *   窗口 1: 覆盖 [2,3] → 第 1 个输出
 *   第 5 个数据点不够一个窗口，floor 模式下丢弃
 *   所以 L_out = floor((5-2)/2) + 1 = 2
 *
 * 【公式】
 *   L_padded = L + padLeft + padRight  （padding 后的总长度）
 *   if ceil_mode:  L_out = ceil((L_padded - ksize) / strides) + 1
 *   else:          L_out = floor((L_padded - ksize) / strides) + 1
 *
 *   附加修正：如果最后一个窗口完全落在左侧 padding 区（起始位置 >= 原始数据末尾），
 *   去掉这个无效窗口：L_out -= 1
 *
 * \param L 输入最后一维长度（可能是 -1 表示动态 shape）
 * \param ksize 池化窗口大小
 * \param strides 滑动步长
 * \param padLeft 左侧 padding 大小
 * \param padRight 右侧 padding 大小
 * \param ceilMode true=向上取整（保留不完整窗口），false=向下取整（丢弃）
 * \return 输出长度 L_out
 */
static int64_t ComputeLOut(int64_t L, int64_t ksize, int64_t strides,
    int64_t padLeft, int64_t padRight, bool ceilMode)
{
    // 空 tensor 特殊处理：输入长度为 0 时输出也是 0
    if (L == 0) { return 0; }

    int64_t LOut;

    if (ceilMode) {
        // ceil 模式：(L_padded - ksize + strides - 1) / strides 是整数除法实现 ceil 的技巧
        // 例如 (5-2+2-1)/2 = 4/2 = 2, 然后 +1 = 3
        // 完整公式: L_out = ceil((L + padLeft + padRight - ksize) / strides) + 1
        LOut = (L + padLeft + padRight - ksize + strides - 1) / strides + 1;
    } else {
        // floor 模式：整数除法天然就是 floor
        // 例如 (5-2)/2 = 3/2 = 1, 然后 +1 = 2
        // 完整公式: L_out = floor((L + padLeft + padRight - ksize) / strides) + 1
        LOut = (L + padLeft + padRight - ksize) / strides + 1;
    }

    // 附加修正：检查最后一个窗口是否完全落在左侧 padding 区
    // 如果最后一个窗口的起始位置 >= 原始数据的末尾（L + padLeft），
    // 说明这个窗口覆盖的全是 padding 零，没有实际意义，去掉它
    // 条件: padLeft > 0 且 (L_out - 1) * strides >= L + padLeft
    if (padLeft > 0 && (LOut - 1) * strides >= L + padLeft) {
        LOut -= 1;
    }

    // 防御性处理：确保 L_out 不为负
    if (LOut < 0) { LOut = 0; }

    return LOut;
}

// ═══════════════════════════════════════════════════════════════
// InferShapeAvgPool1D — 推导输出 shape
// ═══════════════════════════════════════════════════════════════

/*!
 * \brief 推导输出 y 的 shape（形状）
 *
 * 【整体逻辑】
 * 1. 获取输入 x 的 shape
 * 2. 校验维度数（3~8 维）
 * 3. 获取并校验属性值（ksize/strides/pads）
 * 4. 用 ComputeLOut 计算输出最后一维的长度
 * 5. 输出 shape = 输入 shape，仅最后一维替换为 L_out
 *
 * 【举例】
 * 输入 x shape = (2, 3, 5)，ksize=2, strides=2, pads=[0,0], ceil_mode=false
 * → L_out = floor((5-2)/2)+1 = 2
 * → 输出 y shape = (2, 3, 2)  （前面维度不变，最后一维从 5 变成 2）
 *
 * \param context 框架提供的推导上下文，包含输入 shape 和属性
 * \return GRAPH_SUCCESS 或 GRAPH_FAILED
 */
static ge::graphStatus InferShapeAvgPool1D(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeAvgPool1D");

    // ── 第 1 步：获取输入和输出的 shape 对象 ──
    // xShape 是只读的输入 shape，yShape 是要填写的输出 shape
    const gert::Shape* xShape = context->GetInputShape(IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);  // 空指针检查
    gert::Shape* yShape = context->GetOutputShape(IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // ── 第 2 步：处理 Unknown Rank（完全未知维度数）──
    // 如果输入维度数完全未知（动态 rank），输出也设为完全未知
    if (Ops::Base::IsUnknownRank(*xShape)) {
        Ops::Base::SetUnknownRank(*yShape);
        return ge::GRAPH_SUCCESS;
    }

    // ── 第 3 步：校验维度数 ──
    int64_t dimNum = static_cast<int64_t>(xShape->GetDimNum());

    // 维度数必须 >= 3（至少要有 batch + channel + length 三维）
    OP_CHECK_IF(dimNum < MIN_RANK,
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), "x",
            std::to_string(dimNum).c_str(), "rank must be >= 3"),
        return ge::GRAPH_FAILED);

    // 维度数必须 <= 8（ND 格式上限）
    OP_CHECK_IF(dimNum > MAX_RANK,
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), "x",
            std::to_string(dimNum).c_str(), "rank must be <= 8 for ND format"),
        return ge::GRAPH_FAILED);

    // ── 第 4 步：获取属性值 ──
    // 属性通过索引获取，索引对应 def.cpp 中的声明顺序：
    //   索引 0 = ksize, 1 = strides, 2 = pads, 3 = ceil_mode, 4 = count_include_pad
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    // 获取 ksize（索引 0）
    const auto* ksizePtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, ksizePtr);
    int64_t ksize = *ksizePtr;

    // 获取 strides（索引 1）
    const auto* stridesPtr = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, stridesPtr);
    int64_t strides = *stridesPtr;

    // 获取 pads（索引 2）—— ListInt 类型，通过 ContinuousVector 获取
    const auto* padsVec = attrs->GetAttrPointer<gert::ContinuousVector>(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, padsVec);

    // pads 必须恰好有 2 个元素 [pad_left, pad_right]
    OP_CHECK_IF(padsVec->GetSize() != PAD_LIST_SIZE,
        OP_LOGE_FOR_INVALID_LISTSIZE(context->GetNodeName(), "pads",
            std::to_string(padsVec->GetSize()).c_str(), "2"),
        return ge::GRAPH_FAILED);

    // 从 ContinuousVector 中取出实际的数据指针
    const int64_t* pads = static_cast<const int64_t*>(padsVec->GetData());
    OP_CHECK_NULL_WITH_CONTEXT(context, pads);
    int64_t padLeft = pads[0];   // 第 0 个元素是左 padding
    int64_t padRight = pads[1];  // 第 1 个元素是右 padding

    // 获取 ceil_mode（索引 3）—— 可选属性，指针可能为 null，用默认值 false
    const auto* ceilModePtr = attrs->GetAttrPointer<bool>(3);
    bool ceilMode = (ceilModePtr != nullptr) ? *ceilModePtr : false;

    // ── 第 5 步：校验属性值域 ──
    // ksize 必须 >= 1（窗口大小不能为 0 或负数）
    OP_CHECK_IF(ksize < 1,
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "ksize",
            std::to_string(ksize).c_str(), ">= 1"),
        return ge::GRAPH_FAILED);

    // strides 必须 >= 1（步长不能为 0，否则无限循环）
    OP_CHECK_IF(strides < 1,
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "strides",
            std::to_string(strides).c_str(), ">= 1"),
        return ge::GRAPH_FAILED);

    // pads 元素必须 >= 0（padding 不能为负数）
    OP_CHECK_IF(padLeft < 0 || padRight < 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "pads",
            ("[" + std::to_string(padLeft) + ", " + std::to_string(padRight) + "]").c_str(),
            "pads elements must be >= 0"),
        return ge::GRAPH_FAILED);

    // ── 第 6 步：计算 L_out ──
    // L = 输入最后一维的长度
    // 注意：infershape 阶段 L 可能是 -1（动态 shape），此时 ComputeLOut 会返回 -1
    int64_t L = xShape->GetDim(static_cast<size_t>(dimNum - 1));
    int64_t LOut = ComputeLOut(L, ksize, strides, padLeft, padRight, ceilMode);

    // ── 第 7 步：设置输出 shape ──
    // 输出 shape = 输入 shape，仅最后一维替换为 L_out
    // 如果输入最后一维是 -1（动态），输出最后一维也设为 -1
    yShape->SetDimNum(static_cast<size_t>(dimNum));
    for (int64_t i = 0; i < dimNum; i++) {
        int64_t srcDim = xShape->GetDim(static_cast<size_t>(i));
        if (i == dimNum - 1) {
            // 最后一维：替换为 L_out（动态 shape 时保持 -1）
            yShape->SetDim(static_cast<size_t>(i), (srcDim == UNKNOWN_DIM) ? UNKNOWN_DIM : LOut);
        } else {
            // 非最后一维：直接复制输入的维度大小
            yShape->SetDim(static_cast<size_t>(i), srcDim);
        }
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeAvgPool1D, L_out=%ld", LOut);
    return ge::GRAPH_SUCCESS;
}

// ═══════════════════════════════════════════════════════════════
// InferDataTypeAvgPool1D — 推导输出 dtype
// ═══════════════════════════════════════════════════════════════

/*!
 * \brief 推导输出 y 的 dtype（数据类型）
 *
 * 【逻辑很简单】
 * 1. 获取输入 x 的 dtype
 * 2. 校验 dtype 是 float16 或 float32
 * 3. 输出 dtype = 输入 dtype（输入是什么类型，输出就是什么类型）
 *
 * \param context 框架提供的推导上下文
 * \return GRAPH_SUCCESS 或 GRAPH_FAILED
 */
static ge::graphStatus InferDataTypeAvgPool1D(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeAvgPool1D");

    // 获取输入 x 的数据类型
    ge::DataType xDtype = context->GetInputDataType(IDX_X);

    // 校验：只支持 float16 和 float32，其他类型报错
    OP_CHECK_IF(xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "x",
            Ops::Base::ToString(xDtype).c_str(), "dtype must be float16 or float32"),
        return ge::GRAPH_FAILED);

    // 输出 dtype = 输入 dtype
    // 例如输入是 float16，输出也是 float16
    context->SetOutputDataType(IDX_Y, xDtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeAvgPool1D");
    return ge::GRAPH_SUCCESS;
}

// ═══════════════════════════════════════════════════════════════
// 注册——将推导函数注册到框架
// ═══════════════════════════════════════════════════════════════
// IMPL_OP_INFERSHAPE 宏：注册算子 AvgPool1d 的 infershape 实现
// .InferShape(InferShapeAvgPool1D)  → 注册 shape 推导函数
// .InferDataType(InferDataTypeAvgPool1D) → 注册 dtype 推导函数
// 框架在图编译阶段会自动调用这两个函数
IMPL_OP_INFERSHAPE(AvgPool1d).InferShape(InferShapeAvgPool1D).InferDataType(InferDataTypeAvgPool1D);
}  // namespace ops
