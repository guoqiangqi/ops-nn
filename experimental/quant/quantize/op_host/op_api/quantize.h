/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the repository root for the full text of the License.
 */

/**
 * \file quantize.h
 * \brief Quantize算子L0级接口定义（重构版本）
 * 
 * \details 
 * 本文件重构为标准L0接口定义，参考quant/quantize标准版本：
 * - 仅定义l0op::Quantize接口
 * - 移除所有自定义数据结构和辅助函数
 * - 由框架标准接口处理所有内部逻辑
 * 
 * 重构日期: 2025-05-09
 * 重构版本: v2.0 (Standard L0 Interface)
 */

#ifndef OP_API_QUANTIZE_H
#define OP_API_QUANTIZE_H

#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"

namespace l0op {

/**
 * \brief Quantize算子L0级接口
 * 
 * \param [in] x 输入tensor，支持FLOAT/FLOAT16/BF16类型
 * \param [in] scales 缩放因子tensor，支持FLOAT/FLOAT16/BF16类型
 * \param [in] zeroPoints 零点tensor，支持INT8/UINT8/INT32/BF16/FLOAT类型，可选
 * \param [in] dtype 输出数据类型，支持INT8/UINT8/INT32
 * \param [in] axis 量化轴
 * \param [in] executor ACLNN执行器
 * \return const aclTensor* 量化结果tensor
 */
const aclTensor* Quantize(
    const aclTensor* x, 
    const aclTensor* scales, 
    const aclTensor* zeroPoints, 
    op::DataType dtype, 
    int32_t axis,
    aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_QUANTIZE_H