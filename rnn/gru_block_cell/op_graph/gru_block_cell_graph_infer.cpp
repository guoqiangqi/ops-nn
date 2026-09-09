/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// gru_block_cell_package/op_graph/gru_block_cell_graph_infer.cpp
// =============================================================================
//
// ROLE: Graph-level data type / format inference for the GruBlockCell operator.
//   按 DESIGN.md §3.2 实现（GEIR 数值用例的输出 dtype 契约来源）：
//     - r/u/c/h dtype = x.dtype（无 promotion，单 dtype 语义）；
//     - 校验 6 输入 dtype 一致后透传；不一致报错（§3.2 / §2.2 组合一致性）。
//   增补图模式参数校验（输出侧 dtype/format 描述符校验语义，
//   对齐 ACLNN 输出描述符校验 ACL_ERROR_DTYPES_NOT_MATCH / FORMAT_NOT_MATCH）：
//     - 声明输出 dtype 冲突拒绝：声明具体（非 DT_UNDEFINED）且 ≠ x.dtype → 拒绝；
//     - InferFormat 回调（V2 同一注册面）：全算子 ND-only（DESIGN §2.3），
//       输入非 ND / 声明输出非 ND → 拒绝，输出推导恒 ND。
//
//   注册面：InferShape/InferDataType 经 IMPL_OP_INFERSHAPE 分离注册，Tiling 经
//   IMPL_OP_OPTILING 注册（op_host/arch35/gru_block_cell_tiling_arch35.cpp）。
//
// CONTENTS:
//   - InferDataTypeForGruBlockCell() — the type inference function
//   - InferFormatForGruBlockCell() — the format inference function
//   - IMPL_OP(GruBlockCell).InferDataType(...).InferFormat(...) — registration
// =============================================================================

#include "register/op_impl_registry.h"        // IMPL_OP macro for operator registration
#include "op_common/log/log.h"                // OP_LOGE
#include "exe_graph/runtime/storage_format.h" // gert::StorageFormat
#include "graph/infer_format_context.h"       // gert::InferFormatContext

using namespace ge;

namespace ops {

// ---------------------------------------------------------------------------
// InferDataTypeForGruBlockCell(context) — data type inference callback
//
// DESIGN §3.2：r/u/c/h dtype = x.dtype，校验 6 输入 dtype 一致后透传。
//
// Parameters:
//   context — InferDataTypeContext that provides access to input dtypes
//             and allows setting output dtypes
//
// Returns: ge::graphStatus — ge::GRAPH_SUCCESS on success
// ---------------------------------------------------------------------------
static ge::graphStatus InferDataTypeForGruBlockCell(gert::InferDataTypeContext* context)
{
    // DESIGN §3.2：r/u/c/h dtype = x.dtype；校验 6 输入 dtype 一致后透传
    // （fp32-only 的组合约束由 TilingFunc 前置 gate 承载，§9.3 [V1]）。
    constexpr size_t kInputNum = 6;  // x/hPrev/wRu/wC/bRu/bC（DESIGN §2.1）
    constexpr size_t kOutputNum = 4; // r/u/c/h
    const ge::DataType xDtype = context->GetInputDataType(0);
    for (size_t i = 1; i < kInputNum; ++i) {
        if (context->GetInputDataType(i) != xDtype) {
            OP_LOGE(context->GetNodeName(),
                    "dtype mismatch: input[%zu] dtype=%d != input[0] dtype=%d (6 inputs must share one dtype)", i,
                    static_cast<int32_t>(context->GetInputDataType(i)), static_cast<int32_t>(xDtype));
            return ge::GRAPH_FAILED;
        }
    }
    for (size_t k = 0; k < kOutputNum; ++k) {
        // 声明输出 dtype 冲突拒绝（图模式参数校验）：spec dtype_policy
        // 输出 ≡ x.dtype；声明具体（非 DT_UNDEFINED）且不一致 → 拒绝
        // （L2 exc_dtype 输出侧语义，对齐 ACLNN ACL_ERROR_DTYPES_NOT_MATCH）。
        const ge::DataType declared = context->GetOutputDataType(k);
        if (declared != ge::DT_UNDEFINED && declared != xDtype) {
            OP_LOGE(context->GetNodeName(),
                    "dtype mismatch: output[%zu] declared dtype=%d != derived dtype=%d (outputs must share x dtype)", k,
                    static_cast<int32_t>(declared), static_cast<int32_t>(xDtype));
            return ge::GRAPH_FAILED;
        }
        // SetOutputDataType 返回值校验，失败即拒绝
        // （InferDataType 输出槽位缺失时静默继续会让下游拿到未推导 dtype）。
        if (context->SetOutputDataType(k, xDtype) != ge::GRAPH_SUCCESS) {
            OP_LOGE(context->GetNodeName(), "failed to set output dtype, index %zu", k);
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// InferFormatForGruBlockCell(context) — format inference callback
//
// DESIGN §2.3 / spec layout：本算子全张量 ND-only（x/hPrev/wRu/wC/bRu/bC 输入
// 与 r/u/c/h 输出均为 ND）。输入非 ND、或声明输出非 ND（如 FRACTAL_NZ）→
// 拒绝（L2 exc_format 输出侧语义；输入侧非 ND 由 tbe adapter 模板约束在编译期
// 拒绝 E90003，此处兜底）。注：实测 CANN 9.0.0 在线 AddGraph 流程不调用本回调，
// 输出侧 format 冲突在在线流程存在框架侧核验缺口（本回调不被调用的路径），
// 由本处兜底检查覆盖可触达路径。
//
// Parameters:
//   context — InferFormatContext providing mutable input/output formats
//
// Returns: ge::graphStatus — ge::GRAPH_SUCCESS on success
// ---------------------------------------------------------------------------
static ge::graphStatus InferFormatForGruBlockCell(gert::InferFormatContext* context)
{
    constexpr size_t kInputNum = 6;  // x/hPrev/wRu/wC/bRu/bC（DESIGN §2.1）
    constexpr size_t kOutputNum = 4; // r/u/c/h
    for (size_t i = 0; i < kInputNum; ++i) {
        const gert::StorageFormat* fmt = context->GetInputFormat(i);
        if (fmt == nullptr) {
            OP_LOGE(context->GetNodeName(), "format inference got null input format, index %zu", i);
            return ge::GRAPH_FAILED;
        }
        if (fmt->GetStorageFormat() != ge::FORMAT_ND) {
            OP_LOGE(context->GetNodeName(), "format mismatch: input[%zu] format=%d is not ND (ND-only operator)", i,
                    static_cast<int32_t>(fmt->GetStorageFormat()));
            return ge::GRAPH_FAILED;
        }
    }
    for (size_t k = 0; k < kOutputNum; ++k) {
        gert::StorageFormat* fmt = context->GetOutputFormat(k);
        if (fmt == nullptr) {
            OP_LOGE(context->GetNodeName(), "format inference got null output format, index %zu", k);
            return ge::GRAPH_FAILED;
        }
        if (fmt->GetStorageFormat() != ge::FORMAT_ND) {
            OP_LOGE(context->GetNodeName(),
                    "format mismatch: output[%zu] declared format=%d is not ND (ND-only operator)", k,
                    static_cast<int32_t>(fmt->GetStorageFormat()));
            return ge::GRAPH_FAILED;
        }
        fmt->SetOriginFormat(ge::FORMAT_ND);
        fmt->SetStorageFormat(ge::FORMAT_ND);
    }
    return ge::GRAPH_SUCCESS;
}

// IMPL_OP(GruBlockCell).InferDataType(func).InferFormat(func):
//   Registers InferDataTypeForGruBlockCell and InferFormatForGruBlockCell as
//   the type/format inference functions for the GruBlockCell operator type
//  （与 IMPL_OP_INFERSHAPE 同一 OpImplRegisterV2 注册面，即 InferShape/
//   InferDataType 分离注册；此处沿用 IMPL_OP 形态——IMPL_OP_INFERSHAPE 展开为
//   非 static 符号，同名算子仅允许在单一编译单元使用，infershape.cpp 已占用。
//   InferFormat 追加于同一注册链）。
IMPL_OP(GruBlockCell).InferDataType(InferDataTypeForGruBlockCell).InferFormat(InferFormatForGruBlockCell);
} // namespace ops
