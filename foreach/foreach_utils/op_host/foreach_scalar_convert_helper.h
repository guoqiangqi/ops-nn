/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FOREACH_SCALAR_CONVERT_HELPER_H_
#define FOREACH_SCALAR_CONVERT_HELPER_H_

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_log.h"

namespace OpCmd {
namespace Foreach {

/*!
 * \brief 将 aclScalar 转换为下发 L0 Foreach 算子所需的标量 tensor，并统一各 Foreach 算子的
 *        标量提升规则，避免同一段转换逻辑在多个 aclnn 入口各自维护时出现行为不一致。
 *
 * \par 提升规则（与各算子 docs 声明的 scalar 支持列表一致）
 * - x 为 BF16：标量统一提升为 DT_FLOAT。BF16 只有 8 位尾数，直接按 x 的 dtype 参与计算会引入
 *   双重舍入；提升到 FP32 计算后再按 out dtype 舍入一次，语义与 PyTorch foreach 对齐。
 * - x 为 FLOAT16：标量统一提升为 DT_FLOAT。这是本 helper 要解决的核心缺陷：历史上部分
 *   aclnn 入口在 x=FLOAT16 分支把标量按 x 的 dtype（FLOAT16）下发，DOUBLE/FLOAT 标量先被
 *   截断成 FP16。当标量超出 FP16 表示范围（如 70000.0 > 65504）时会变成 inf，输出整块为 0，
 *   且返回码正常，属于静默错数据；即使不溢出，DOUBLE 也被截成 FP16，文档声明的 DOUBLE
 *   通路名存实亡。提升到 FP32 后由 kernel 按 FP32 参与计算，回写时按 out dtype 舍入。
 * - x 为整型（INT8/INT16/UINT8/INT32）：标量统一转换为 DT_INT32（kernel 侧整型通路统一按
 *   INT32 处理；标量声明支持 INT32/INT64，INT64 值域超出 INT32 时由 CheckScalarValueValid/
 *   调用方提前拦截）。若 allowInt64 为 true 且 x 为 INT64，则保持 DT_INT64 下发。
 * - 其余 dtype：按 x 的 dtype 原样转换，与历史行为一致。
 *
 * \param scalar 输入标量，不能为空
 * \param xDtype x（tensorList 首元素）的 dtype，决定提升目标
 * \param executor 当前 executor，用于 ConvertToTensor
 * \param upcastFloat16Scalar FP16 x 时是否把标量提升为 FLOAT32（默认 true）。非 regbase 平台
 *                            （ascend910b 等）二进制只注册 {F16/F16} 组合，须传 false 保留原样。
 * \return 转换后的标量 tensor；输入非法或转换失败返回 nullptr
 */
inline const aclTensor* ForeachConvertScalarTensor(const aclScalar* scalar, op::DataType xDtype,
                                                   aclOpExecutor* executor, bool upcastFloat16Scalar = true)
{
    OP_CHECK_NULL(scalar, return nullptr);
    OP_CHECK_NULL(executor, return nullptr);

    op::DataType scalarDtype;
    switch (xDtype) {
        case op::DataType::DT_FLOAT16:
            // FLOAT16 通路：仅 regbase 平台（ascend950 等）把标量提升为 FLOAT32——其 tiling
            // SUPPORT_DTYPE_COMB 含 {F16/F32}；DOUBLE/FLOAT 标量若按 x dtype 下发会先被截成
            // FP16（超出 FP16 范围时静默变 inf，见各 aclnnForeach*ScalarV2 文档 scalar 行）。
            // 非 regbase 平台（ascend910b 等）二进制只注册 {F16/F16} 组合、kernel 按
            // DTYPE_SCALAR=FP16 读标量，提升会下发未注册组合，故按 x dtype 原样保留。
            if (!upcastFloat16Scalar) {
                scalarDtype = xDtype;
                break;
            }
            // FALLTHROUGH
        case op::DataType::DT_BF16:
            // BF16 通路：标量提升为 FP32 参与计算避免双重舍入（910b 注册组合即为 BF16/F32）
            scalarDtype = op::DataType::DT_FLOAT;
            break;
        case op::DataType::DT_INT8:
        case op::DataType::DT_INT16:
        case op::DataType::DT_UINT8:
            // 低整型通路：kernel 统一按 INT32 处理
            scalarDtype = op::DataType::DT_INT32;
            break;
        default:
            // FLOAT/DOUBLE/INT64 等其余通路按 x 的 dtype 原样下发
            scalarDtype = xDtype;
            break;
    }
    return executor->ConvertToTensor(scalar, scalarDtype);
}

} // namespace Foreach
} // namespace OpCmd

#endif // FOREACH_SCALAR_CONVERT_HELPER_H_
