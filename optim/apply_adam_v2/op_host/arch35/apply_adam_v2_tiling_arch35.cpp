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
 * \file apply_adam_v2_tiling_arch35.cpp
 * \brief ApplyAdamV2 tiling implementation for arch35
 */
#include "apply_adam_v2_tiling_arch35.h"
#include "../../op_kernel/arch35/apply_adam_v2_struct.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <graph/utils/type_utils.h>
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/soc_spec.h"

using namespace ge;

// ============================================================
// Tiling function module
// ============================================================

namespace apply_adam_v2 {

bool CheckBroadcastShape(
    const std::vector<std::vector<int64_t>>& padded_in,
    const std::vector<std::vector<int64_t>>& padded_out,
    int64_t max_rank)
{
    for (int64_t d = 0; d < max_rank; d++) {
        int64_t ref = -1;
        for (size_t i = 0; i < padded_in.size(); i++) {
            if (padded_in[i][d] != 1) {
                if (ref == -1) ref = padded_in[i][d];
                else if (padded_in[i][d] != ref) {
                    OP_LOGE("CheckBroadcastShape", "dim %d broadcast incompatible: input[%d] size %d != %d",
                            (int)d, (int)i, (int)padded_in[i][d], (int)ref);
                    return false;
                }
            }
        }
        for (size_t i = 0; i < padded_out.size(); i++) {
            if (padded_out[i][d] != 1) {
                if (ref == -1) ref = padded_out[i][d];
                else if (padded_out[i][d] != ref) {
                    OP_LOGE("CheckBroadcastShape", "dim %d broadcast incompatible: output[%d] size %d != %d",
                            (int)d, (int)i, (int)padded_out[i][d], (int)ref);
                    return false;
                }
            }
        }
    }
    return true;
}

bool PadAndSqueeze(
    const std::vector<std::vector<int64_t>>& input_shapes,
    const std::vector<std::vector<int64_t>>& output_shapes,
    std::vector<int64_t>&                    maximum_bro_shape,
    std::vector<std::vector<int64_t>>&       normal_input_shapes,
    std::vector<std::vector<int64_t>>&       normal_output_shapes)
{
    int64_t num_inputs  = (int64_t)input_shapes.size();
    int64_t num_outputs = (int64_t)output_shapes.size();
    int64_t max_rank = 0;
    for (auto& s : input_shapes)
        max_rank = std::max(max_rank, (int64_t)s.size());
    for (auto& s : output_shapes)
        max_rank = std::max(max_rank, (int64_t)s.size());

    auto pad = [&](const std::vector<int64_t>& s) {
        std::vector<int64_t> p;
        p.assign(max_rank - (int64_t)s.size(), 1);
        p.insert(p.end(), s.begin(), s.end());
        return p;
    };
    std::vector<std::vector<int64_t>> padded_in(num_inputs), padded_out(num_outputs);
    for (int64_t i = 0; i < num_inputs; i++) padded_in[i]  = pad(input_shapes[i]);
    for (int64_t i = 0; i < num_outputs; i++) padded_out[i] = pad(output_shapes[i]);

    maximum_bro_shape.clear();
    normal_input_shapes.assign(num_inputs, std::vector<int64_t>());
    normal_output_shapes.assign(num_outputs, std::vector<int64_t>());
    for (int64_t d = 0; d < max_rank; d++) {
        bool all_one = true;
        int64_t max_dim = 0;
        for (int64_t i = 0; i < num_inputs; i++) {
            if (padded_in[i][d] != 1) all_one = false;
            max_dim = std::max(max_dim, padded_in[i][d]);
        }
        for (int64_t i = 0; i < num_outputs; i++) {
            if (padded_out[i][d] != 1) all_one = false;
            max_dim = std::max(max_dim, padded_out[i][d]);
        }
        if (!all_one) {
            maximum_bro_shape.push_back(max_dim);
            for (int64_t i = 0; i < num_inputs; i++) normal_input_shapes[i].push_back(padded_in[i][d]);
            for (int64_t i = 0; i < num_outputs; i++) normal_output_shapes[i].push_back(padded_out[i][d]);
        }
    }
    if (maximum_bro_shape.empty()) {
        maximum_bro_shape.push_back(1);
        for (int64_t i = 0; i < num_inputs; i++) normal_input_shapes[i].push_back(1);
        for (int64_t i = 0; i < num_outputs; i++) normal_output_shapes[i].push_back(1);
    }
    return true;
}

bool FindSplitAxis(const std::vector<int64_t>& max_bro_shape,
    int64_t dtype_size, int64_t ub_per_core, int64_t phys_nodes, SplitResult& out)
{
    int64_t per_buf_bytes = (ub_per_core / phys_nodes) & ~31LL;
    int64_t per_buf_elems = per_buf_bytes / dtype_size;
    int64_t rank = (int64_t)max_bro_shape.size();
    int64_t inner = 1;
    for (int64_t k = rank - 1; k >= 0; k--) {
        if (max_bro_shape[k] * inner > per_buf_elems) {
            out.a_i = per_buf_elems / inner;
            out.a_o = (max_bro_shape[k] + out.a_i - 1) / out.a_i;
            int64_t rem = max_bro_shape[k] % out.a_i;
            out.a_i_tail = (rem == 0) ? out.a_i : rem;
            out.axis = k;
            return true;
        }
        if (k == 0) {
            out.axis = 0;
            out.a_i = max_bro_shape[0];
            out.a_o = 1;
            out.a_i_tail = max_bro_shape[0];
            return true;
        }
        inner *= max_bro_shape[k];
    }
    return true;
}

bool MultiCoreSplit(const std::vector<int64_t>& max_bro_shape,
    const SplitResult& ub_split, int64_t max_cores, MultiCoreResult& out)
{
    int64_t k = ub_split.axis, outer_prod = 1;
    for (int64_t j = 0; j < k; j++) outer_prod *= max_bro_shape[j];
    out.total_tiles = outer_prod * ub_split.a_o;
    out.num_cores   = (out.total_tiles < max_cores) ? out.total_tiles : max_cores;
    out.tiles_main  = out.total_tiles / out.num_cores;
    out.cores_tail  = out.total_tiles % out.num_cores;
    return true;
}

bool PrecomputeInputStrides(const std::vector<int64_t>& s, std::vector<int64_t>& strides) {
    int64_t rank = (int64_t)s.size();
    strides.assign(rank, 0);
    for (int64_t d = rank - 1; d >= 0; d--) {
        if (s[d] == 1) { strides[d] = 0; continue; }
        int64_t prod = 1;
        for (int64_t j = d + 1; j < rank; j++) prod *= s[j];
        strides[d] = prod;
    }
    return true;
}

bool PrecomputeOutputStrides(const std::vector<int64_t>& s, std::vector<int64_t>& strides) {
    int64_t rank = (int64_t)s.size();
    strides.assign(rank, 0);
    for (int64_t d = rank - 1; d >= 0; d--) {
        if (s[d] == 1) { strides[d] = 0; continue; }
        int64_t prod = 1;
        for (int64_t j = d + 1; j < rank; j++) prod *= s[j];
        strides[d] = prod;
    }
    return true;
}

} // namespace apply_adam_v2

// ============================================================
// ApplyAdamV2Tiling - CANN mainline
// ============================================================

namespace optiling {

using namespace apply_adam_v2;

static std::string Arr2String(const int64_t* arr, int64_t n)
{
    std::ostringstream oss;
    oss << "[";
    if (n > 0) {
        for (int64_t i = 0; i < n - 1; ++i) {
            oss << arr[i] << ",";
        }
        oss << arr[n - 1];
    }
    oss << "]";
    return oss.str();
}

ApplyAdamV2Tiling::ApplyAdamV2Tiling(gert::TilingContext* ctx) : ctx_(ctx) {}

ge::graphStatus ApplyAdamV2Tiling::GetShapeInfo()
{
    auto compileInfo = reinterpret_cast<const ApplyAdamV2CompileInfo*>(ctx_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, compileInfo);

    // Read input shapes (12 inputs: var,m,v,lr,beta1,beta2,epsilon,grad,max_grad_norm,global_grad_norm,weight_decay,step_size)
    for (size_t i = 0; i < ctx_->GetComputeNodeInfo()->GetInputsNum(); ++i) {
        auto shape = ctx_->GetInputShape(i); OP_CHECK_NULL_WITH_CONTEXT(ctx_, shape);
        std::vector<int64_t> dims;
        gert::Shape s = shape->GetStorageShape();
        for (size_t d = 0; d < s.GetDimNum(); ++d) dims.push_back(s.GetDim(d));
        raw_input_shapes_.push_back(dims);
    }
    // Read output shapes (3 outputs: var_out, m_out, v_out)
    for (size_t i = 0; i < ctx_->GetComputeNodeInfo()->GetOutputsNum(); ++i) {
        auto shape = ctx_->GetOutputShape(i); OP_CHECK_NULL_WITH_CONTEXT(ctx_, shape);
        std::vector<int64_t> dims;
        gert::Shape s = shape->GetStorageShape();
        for (size_t d = 0; d < s.GetDimNum(); ++d) dims.push_back(s.GetDim(d));
        raw_output_shapes_.push_back(dims);
    }

    // Read dtype from first input (var)
    auto inputDesc = ctx_->GetInputDesc(0); OP_CHECK_NULL_WITH_CONTEXT(ctx_, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    if (dtype == ge::DT_FLOAT16)      dtype_size_ = 2;
    else if (dtype == ge::DT_FLOAT)   dtype_size_ = 4;
    else {
        OP_LOGE(ctx_->GetNodeName(), "Unsupported dtype");
        return GRAPH_FAILED;
    }

    // Read adam_mode attribute from compile info (already declared at line 197)
    adam_mode_flag_ = compileInfo->adamModeFlag;

    // Determine optional input presence based on input count
    // Input indices: max_grad_norm=8, step_size=11
    // If the input count is less than 12, optional inputs may be missing
    has_max_grad_norm_ = (raw_input_shapes_.size() > 8 &&
                          !raw_input_shapes_[8].empty() &&
                          raw_input_shapes_[8][0] > 0);
    has_step_size_ = (raw_input_shapes_.size() > 11 &&
                      !raw_input_shapes_[11].empty() &&
                      raw_input_shapes_[11][0] > 0);

    // clip_coeff will be computed in the kernel from GM scalar values
    // (scalar tensor values are not available at host tiling time)
    clip_coeff_ = 1.0f;  // default: no clipping (kernel will override if needed)

    PadAndSqueeze(raw_input_shapes_, raw_output_shapes_,
                  max_bro_shape_, normal_input_shapes_, normal_output_shapes_);
    rank_ = (int64_t)max_bro_shape_.size();

    OP_LOGI(ctx_->GetNodeName(), "GetShapeInfo done rank %ld dtype %ld ub %lu core %lu adam_mode %ld",
        rank_, dtype_size_, compileInfo->ubSize, compileInfo->coreNum, adam_mode_flag_);

    OP_CHECK_IF(
        !CheckBroadcastShape(normal_input_shapes_, normal_output_shapes_, rank_),
        OP_LOGE(ctx_->GetNodeName(), "check broadcast shape failed"),
        return ge::GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

template<int64_t R>
ge::graphStatus ApplyAdamV2Tiling::DoTilingAndSet()
{
    auto* tiling = ctx_->GetTilingData<ApplyAdamV2TilingData<R>>();
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, tiling);

    auto* compileInfo = reinterpret_cast<const ApplyAdamV2CompileInfo*>(
        ctx_->GetCompileInfo());
    int64_t ub_per_core = (int64_t)compileInfo->ubSize;
    int64_t per_buf_bytes = (ub_per_core / kPhysNodes) & ~31LL;

    // Use max(dtype_size, 4) for UB split: FP16 path casts to FP32 in UB,
    // so each element needs 4 bytes of buffer space after Cast.
    int64_t compute_dtype_size = (dtype_size_ < 4) ? 4 : dtype_size_;
    FindSplitAxis(max_bro_shape_, compute_dtype_size, ub_per_core, kPhysNodes, tiling->split);
    MultiCoreSplit(max_bro_shape_, tiling->split, (int64_t)compileInfo->coreNum, tiling->multicore);
    tiling->per_buf_bytes = per_buf_bytes;

    int64_t num_in  = (int64_t)normal_input_shapes_.size();
    int64_t num_out = (int64_t)normal_output_shapes_.size();
    std::vector<std::vector<int64_t>> in_strides(num_in), out_strides(num_out);
    for (int64_t i = 0; i < num_in; i++) PrecomputeInputStrides(normal_input_shapes_[i], in_strides[i]);
    for (int64_t i = 0; i < num_out; i++) PrecomputeOutputStrides(normal_output_shapes_[i], out_strides[i]);

    tiling->rank = rank_;
    int64_t delta = R - rank_;  // front-padding count

    // max_bro_shape: front-pad with 1s, actual values shifted right
    for (int64_t d = 0; d < delta; d++) tiling->max_bro_shape[d] = 1;
    for (int64_t d = 0; d < rank_; d++) tiling->max_bro_shape[d + delta] = max_bro_shape_[d];

    // split axis shifted right by delta
    tiling->split.axis += delta;

    tiling->num_inputs  = num_in;
    tiling->num_outputs = num_out;

    // Each input: front-pad shape=1 stride=0, actual values shifted right
    for (int64_t i = 0; i < num_in; i++) {
        for (int64_t d = 0; d < delta; d++) {
            tiling->input_shapes[i][d]  = 1;
            tiling->input_strides[i][d] = 0;
        }
        for (int64_t d = 0; d < rank_; d++) {
            tiling->input_shapes[i][d + delta]  = normal_input_shapes_[i][d];
            tiling->input_strides[i][d + delta] = in_strides[i][d];
        }
    }
    // Unused input slots: fill with shape=1, stride=0
    for (int64_t i = num_in; i < kMaxInputSlots; i++)
        for (int64_t d = 0; d < R; d++) {
            tiling->input_shapes[i][d]  = 1;
            tiling->input_strides[i][d] = 0;
        }

    // Each output: front-pad shape=1 stride=0, actual values shifted right
    for (int64_t i = 0; i < num_out; i++) {
        for (int64_t d = 0; d < delta; d++) {
            tiling->output_shapes[i][d]  = 1;
            tiling->output_strides[i][d] = 0;
        }
        for (int64_t d = 0; d < rank_; d++) {
            tiling->output_shapes[i][d + delta]  = normal_output_shapes_[i][d];
            tiling->output_strides[i][d + delta] = out_strides[i][d];
        }
    }
    // Unused output slots: fill with shape=1, stride=0
    for (int64_t i = num_out; i < kMaxOutputSlots; i++)
        for (int64_t d = 0; d < R; d++) {
            tiling->output_shapes[i][d]  = 1;
            tiling->output_strides[i][d] = 0;
        }

    // ApplyAdamV2 specific fields
    tiling->adam_mode_flag = adam_mode_flag_;
    tiling->clip_coeff = clip_coeff_;
    tiling->has_max_grad_norm = has_max_grad_norm_ ? 1 : 0;
    tiling->has_step_size = has_step_size_ ? 1 : 0;
    tiling->step_size_val = 0.0f;  // kernel reads from GM if needed
    tiling->lr_val = 0.0f;         // kernel reads from GM if needed

    ctx_->SetBlockDim(tiling->multicore.num_cores);

    OP_LOGI(ctx_->GetNodeName(), "TilingData: per_buf_bytes=%ld rank=%ld->R=%d "
            "max_bro_shape=%s "
            "split(axis=%ld a_i=%ld a_o=%ld a_i_tail=%ld) "
            "multi(cores=%ld tiles=%ld main=%ld core_tail=%ld) num_in=%ld num_out=%ld "
            "adam_mode=%ld clip_coeff=%f",
            tiling->per_buf_bytes, rank_, (int)R,
            Arr2String(tiling->max_bro_shape, R).c_str(),
            tiling->split.axis, tiling->split.a_i, tiling->split.a_o, tiling->split.a_i_tail,
            tiling->multicore.num_cores, tiling->multicore.total_tiles,
            tiling->multicore.tiles_main, tiling->multicore.cores_tail,
            num_in, num_out,
            tiling->adam_mode_flag, tiling->clip_coeff);

    for (int64_t i = 0; i < num_in; i++)
        OP_LOGI(ctx_->GetNodeName(), "TilingData input[%ld]: shape=%s stride=%s",
                i, Arr2String(tiling->input_shapes[i], R).c_str(),
                   Arr2String(tiling->input_strides[i], R).c_str());
    for (int64_t i = 0; i < num_out; i++)
        OP_LOGI(ctx_->GetNodeName(), "TilingData output[%ld]: shape=%s stride=%s",
                i, Arr2String(tiling->output_shapes[i], R).c_str(),
                   Arr2String(tiling->output_strides[i], R).c_str());

    return GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamV2Tiling::RunTiling()
{
    ge::graphStatus ret = GetShapeInfo();
    if (ret != GRAPH_SUCCESS) {
        return ret;
    }

    // Select TilingKey based on dtype + adam_mode
    // Iteration 1: only FP32 adam mode (Key 0)
    int64_t tilingKeyValue = 0;
    if (dtype_size_ == 4) {  // FP32
        tilingKeyValue = (adam_mode_flag_ == 0) ?
            APPLY_ADAM_V2_FP32_ADAM : APPLY_ADAM_V2_FP32_MBART;
    } else {  // FP16
        tilingKeyValue = (adam_mode_flag_ == 0) ?
            APPLY_ADAM_V2_FP16_ADAM : APPLY_ADAM_V2_FP16_MBART;
    }

    // ALWAYS use R=8 for tiling data to match kernel's opParaSize (2104 bytes).
    // For rank <= 4, the extra array slots are front-padded with 1s (shape) and 0s (stride).
    ret = DoTilingAndSet<8>();

    // Set TilingKey (maps to ASCENDC_TPL_SEL index)
    ctx_->SetTilingKey(GET_TPL_TILING_KEY(tilingKeyValue));

    return ret;
}

static ge::graphStatus TilingFuncApplyAdamV2(gert::TilingContext* context)
{
    OP_LOGI(context->GetNodeName(), "Enter ApplyAdamV2TilingFunc");
    ApplyAdamV2Tiling tiling(context);
    auto ret = tiling.RunTiling();
    if (ret != GRAPH_SUCCESS) {
        return ret;
    }
    size_t* workspaces = context->GetWorkspaceSizes(1);
    workspaces[0] = 0;

    return GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForApplyAdamV2(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    auto compileInfo = context->GetCompiledInfo<ApplyAdamV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto ap = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ap.GetCoreNumAiv();
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);

    // Read adam_mode attribute (default "adam" → flag=0)
    compileInfo->adamModeFlag = 0;  // default: adam mode
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > 0) {
        const char* adamMode = attrs->GetStr(0);  // index 0 = adam_mode (first registered attr)
        if (adamMode != nullptr && std::string(adamMode) == "mbart_adam") {
            compileInfo->adamModeFlag = 1;
        }
    }

    return GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ApplyAdamV2).Tiling(TilingFuncApplyAdamV2).TilingParse<ApplyAdamV2CompileInfo>(TilingPrepareForApplyAdamV2);

} // namespace optiling
