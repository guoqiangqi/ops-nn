/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#include "acts_ulq_tiling_arch35.h"
#include "../../op_kernel/arch35/acts_ulq_struct.h"
#include <algorithm>
#include <cstdint>
#include <sstream>
#include <graph/utils/type_utils.h>
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/soc_spec.h"

using namespace ge;

namespace acts_ulq {

bool CheckBroadcastShape(const std::vector<std::vector<int64_t>>& padded_in,
                         const std::vector<std::vector<int64_t>>& padded_out, int64_t max_rank)
{
    const size_t x_idx = 0;
    for (int64_t d = 0; d < max_rank; d++) {
        int64_t x_dim = padded_in[x_idx][d];
        for (size_t i = 1; i < padded_in.size(); i++) {
            int64_t clamp_dim = padded_in[i][d];
            // clamp 输入仅支持标量：每一维大小必须为 1，不与 x 的维度做对齐广播
            if (clamp_dim != 1) {
                OP_LOGE("CheckBroadcastShape",
                        "dim %d: clamp input %zu shape %ld must be 1, only scalar clamp is "
                        "supported",
                        (int)d, i, clamp_dim);
                return false;
            }
        }
        for (size_t i = 0; i < padded_out.size(); i++) {
            int64_t out_dim = padded_out[i][d];
            if (out_dim != x_dim) {
                OP_LOGE("CheckBroadcastShape", "dim %d: output %zu shape %ld must be the same as x shape %ld", (int)d,
                        i, out_dim, x_dim);
                return false;
            }
        }
    }
    return true;
}

bool PadAndSqueeze(const std::vector<std::vector<int64_t>>& input_shapes,
                   const std::vector<std::vector<int64_t>>& output_shapes, std::vector<int64_t>& maximum_bro_shape,
                   std::vector<std::vector<int64_t>>& normal_input_shapes,
                   std::vector<std::vector<int64_t>>& normal_output_shapes)
{
    int64_t num_inputs = (int64_t)input_shapes.size();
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
    for (int64_t i = 0; i < num_inputs; i++)
        padded_in[i] = pad(input_shapes[i]);
    for (int64_t i = 0; i < num_outputs; i++)
        padded_out[i] = pad(output_shapes[i]);

    maximum_bro_shape.clear();
    normal_input_shapes.assign(num_inputs, std::vector<int64_t>());
    normal_output_shapes.assign(num_outputs, std::vector<int64_t>());
    for (int64_t d = 0; d < max_rank; d++) {
        bool all_one = true;
        int64_t max_dim = 0;
        for (int64_t i = 0; i < num_inputs; i++) {
            if (padded_in[i][d] != 1)
                all_one = false;
            max_dim = std::max(max_dim, padded_in[i][d]);
        }
        for (int64_t i = 0; i < num_outputs; i++) {
            if (padded_out[i][d] != 1)
                all_one = false;
            max_dim = std::max(max_dim, padded_out[i][d]);
        }
        if (!all_one) {
            maximum_bro_shape.push_back(max_dim);
            for (int64_t i = 0; i < num_inputs; i++)
                normal_input_shapes[i].push_back(padded_in[i][d]);
            for (int64_t i = 0; i < num_outputs; i++)
                normal_output_shapes[i].push_back(padded_out[i][d]);
        }
    }
    if (maximum_bro_shape.empty()) {
        maximum_bro_shape.push_back(1);
        for (int64_t i = 0; i < num_inputs; i++)
            normal_input_shapes[i].push_back(1);
        for (int64_t i = 0; i < num_outputs; i++)
            normal_output_shapes[i].push_back(1);
    }
    return true;
}

bool FindSplitAxis(const std::vector<int64_t>& max_bro_shape, int64_t ub_per_core, int64_t phys_nodes, SplitResult& out)
{
    int64_t per_buf_bytes = (ub_per_core / phys_nodes) & ~31LL;
    // 切分预算按向量寄存器宽度(256B)向下取整：尾 repeat 的整寄存器载入物理区间
    // 不越出单缓冲分配（LoadAlign 无掩码形态，载入宽度恒为整 256B）
    int64_t per_buf_elems = (per_buf_bytes & ~255LL) / sizeof(float);
    int64_t rank = (int64_t)max_bro_shape.size();
    int64_t inner = 1;
    for (int64_t k = rank - 1; k >= 0; k--) {
        if (max_bro_shape[k] > 0 && inner > INT64_MAX / max_bro_shape[k]) {
            return false;
        }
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

bool MultiCoreSplit(const std::vector<int64_t>& max_bro_shape, const SplitResult& ub_split, int64_t max_cores,
                    MultiCoreResult& out)
{
    int64_t k = ub_split.axis, outer_prod = 1;
    for (int64_t j = 0; j < k; j++) {
        if (max_bro_shape[j] > 0 && outer_prod > INT64_MAX / max_bro_shape[j]) {
            return false;
        }
        outer_prod *= max_bro_shape[j];
    }
    out.total_tiles = outer_prod * ub_split.a_o;
    out.num_cores = (out.total_tiles < max_cores) ? out.total_tiles : max_cores;
    out.tiles_main = out.total_tiles / out.num_cores;
    out.cores_tail = out.total_tiles % out.num_cores;
    return true;
}

bool PrecomputeStrides(const std::vector<int64_t>& s, std::vector<int64_t>& strides)
{
    int64_t rank = (int64_t)s.size();
    strides.assign(rank, 0);
    for (int64_t d = rank - 1; d >= 0; d--) {
        if (s[d] == 1) {
            strides[d] = 0;
            continue;
        }
        int64_t prod = 1;
        for (int64_t j = d + 1; j < rank; j++)
            prod *= s[j];
        strides[d] = prod;
    }
    return true;
}

} // namespace acts_ulq

namespace optiling {

using namespace acts_ulq;

// x 的秩约束按压缩前的原始形状判定：PadAndSqueeze 会移除全 1 轴，
// 全 1 维的越界秩输入压缩后的秩不反映原始维度数
static bool CheckRawRank(const char* nodeName, const std::vector<int64_t>& rawXShape)
{
    constexpr int64_t kMaxSupportedRank = 8;
    if ((int64_t)rawXShape.size() > kMaxSupportedRank) {
        OP_LOGE(nodeName, "ActsULQ: rank of x must be <= 8, but got %zu", rawXShape.size());
        return false;
    }
    return true;
}

// 计算并校验 x 元素总数。含 0 维的 shape 为空 Tensor（元素积恒为 0）：
// 先做全维零扫描（零维存在→元素数归零，跳过溢出检查，避免前缀积先于
// 尾部 0 维触发溢出被误拒），无零维再对正维做逐维溢出检查；溢出返回 false
static bool CalcXElemCount(const char* nodeName, const std::vector<int64_t>& rawXShape, int64_t& xElems)
{
    bool hasZeroDim = false;
    for (auto dim : rawXShape) {
        if (dim == 0) {
            hasZeroDim = true;
            break;
        }
    }
    if (hasZeroDim) {
        xElems = 0;
        return true;
    }
    xElems = 1;
    for (auto dim : rawXShape) {
        if (dim > 0 && xElems > INT64_MAX / dim) {
            OP_LOGE(nodeName, "ActsULQ: element count of x overflows int64");
            return false;
        }
        xElems *= dim;
    }
    return true;
}

// 占位 shape 判定：任一输入/输出 shape 携带动态标记（-1/-2）时为占位形态。
// GE 图编译期会对 PlaceHolder 子图调用一次 tiling（shape 为 -1/-2 占位），
// 校验与切分计算在该形态下无意义，运行期以具体化形状重走完整校验
static bool HasUnknownDim(const std::vector<std::vector<int64_t>>& inputShapes,
                          const std::vector<std::vector<int64_t>>& outputShapes)
{
    for (const auto& shape : inputShapes) {
        for (auto dim : shape) {
            if (dim < 0) {
                return true;
            }
        }
    }
    for (const auto& shape : outputShapes) {
        for (auto dim : shape) {
            if (dim < 0) {
                return true;
            }
        }
    }
    return false;
}

// clamp_min/clamp_max 的 dtype 须与 x 一致：kernel 按 x 的 dtype 解释 clamp
// 缓冲数据；输出 x 的 dtype 供缓冲路径选择
static bool CheckClampDtypeMatch(gert::TilingContext* ctx, ge::DataType& xDtype)
{
    // dtype 取编译期 TensorDesc 元数据（GetInputTensor 未声明数据依赖时返回空，不可作为依据）
    const gert::CompileTimeTensorDesc* inputDesc = ctx->GetInputDesc(0);
    const gert::CompileTimeTensorDesc* clampMinDesc = ctx->GetInputDesc(1);
    const gert::CompileTimeTensorDesc* clampMaxDesc = ctx->GetInputDesc(2);
    OP_CHECK_IF(inputDesc == nullptr || clampMinDesc == nullptr || clampMaxDesc == nullptr,
                OP_LOGE(ctx->GetNodeName(), "ActsULQ: input desc of x/clamp_min/clamp_max must not be null"),
                return false);
    xDtype = inputDesc->GetDataType();
    OP_CHECK_IF(clampMinDesc->GetDataType() != xDtype || clampMaxDesc->GetDataType() != xDtype,
                OP_LOGE(ctx->GetNodeName(),
                        "ActsULQ: dtype of clamp_min/clamp_max must be the same as x, but got "
                        "x[%d], clamp_min[%d], clamp_max[%d]",
                        static_cast<int32_t>(xDtype), static_cast<int32_t>(clampMinDesc->GetDataType()),
                        static_cast<int32_t>(clampMaxDesc->GetDataType())),
                return false);
    return true;
}

// num_bits 仅支持 8：kernel 的量化步长按 8bit 语义实现
static bool CheckNumBits(int64_t numBits, const char* nodeName)
{
    if (numBits != 8) {
        OP_LOGE(nodeName, "ActsULQ: num_bits only supports 8, but got %ld", numBits);
        return false;
    }
    return true;
}

static std::string Arr2String(const int64_t* arr, int64_t n)
{
    std::ostringstream oss;
    oss << "[";
    if (n > 0) {
        for (int64_t i = 0; i < n - 1; ++i)
            oss << arr[i] << ",";
        oss << arr[n - 1];
    }
    oss << "]";
    return oss.str();
}

template <int64_t R>
static void LogTilingData(const char* nodeName, const ActsUlqTilingData<R>* tiling)
{
    OP_LOGI(nodeName,
            "TilingData: split.axis=%lld split.a_i=%lld split.a_o=%lld split.a_i_tail=%lld "
            "multicore.num_cores=%lld multicore.total_tiles=%lld multicore.tiles_main=%lld "
            "multicore.cores_tail=%lld rank=%lld per_buf_bytes=%lld per_buf_elems=%lld max_bro_shape=%s "
            "num_inputs=%lld num_outputs=%lld fixed_min=%lld num_bits=%lld",
            tiling->split.axis, tiling->split.a_i, tiling->split.a_o, tiling->split.a_i_tail,
            tiling->multicore.num_cores, tiling->multicore.total_tiles, tiling->multicore.tiles_main,
            tiling->multicore.cores_tail, tiling->rank, tiling->per_buf_bytes, tiling->per_buf_elems,
            Arr2String(tiling->max_bro_shape, R).c_str(), tiling->num_inputs, tiling->num_outputs, tiling->fixed_min,
            tiling->num_bits);

    for (int64_t i = 0; i < tiling->num_inputs; i++) {
        OP_LOGI(nodeName, "TilingData input[%lld]: shape=%s stride=%s", i,
                Arr2String(tiling->input_shapes[i], R).c_str(), Arr2String(tiling->input_strides[i], R).c_str());
    }
    for (int64_t i = 0; i < tiling->num_outputs; i++) {
        OP_LOGI(nodeName, "TilingData output[%lld]: shape=%s stride=%s", i,
                Arr2String(tiling->output_shapes[i], R).c_str(), Arr2String(tiling->output_strides[i], R).c_str());
    }
}

ActsUlqTiling::ActsUlqTiling(gert::TilingContext* ctx) : ctx_(ctx) {}

ge::graphStatus ActsUlqTiling::GetShapeInfo()
{
    auto compileInfo = static_cast<const ActsUlqCompileInfo*>(ctx_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, compileInfo);
    for (size_t i = 0; i < ctx_->GetComputeNodeInfo()->GetInputsNum(); ++i) {
        auto shape = ctx_->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, shape);
        std::vector<int64_t> dims;
        gert::Shape s = shape->GetStorageShape();
        for (size_t d = 0; d < s.GetDimNum(); ++d)
            dims.push_back(s.GetDim(d));
        raw_input_shapes_.push_back(dims);
    }
    for (size_t i = 0; i < ctx_->GetComputeNodeInfo()->GetOutputsNum(); ++i) {
        auto shape = ctx_->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, shape);
        std::vector<int64_t> dims;
        gert::Shape s = shape->GetStorageShape();
        for (size_t d = 0; d < s.GetDimNum(); ++d)
            dims.push_back(s.GetDim(d));
        raw_output_shapes_.push_back(dims);
    }

    // 占位 tiling 走空 Tensor 同款空切分形态（split/tiles 全 0），
    // 具体化后由运行期 tiling 重走完整校验（元素个数等约束语义保留）
    if (HasUnknownDim(raw_input_shapes_, raw_output_shapes_)) {
        is_empty_ = true;
        rank_ = 1;
        max_bro_shape_.assign(1, 1);
        normal_input_shapes_.assign(raw_input_shapes_.size(), std::vector<int64_t>{1});
        normal_output_shapes_.assign(raw_output_shapes_.size(), std::vector<int64_t>{1});
        return GRAPH_SUCCESS;
    }

    constexpr int64_t kMaxSupportedRank = 8;
    if (!CheckRawRank(ctx_->GetNodeName(), raw_input_shapes_[0])) {
        return ge::GRAPH_FAILED;
    }

    PadAndSqueeze(raw_input_shapes_, raw_output_shapes_, max_bro_shape_, normal_input_shapes_, normal_output_shapes_);
    rank_ = (int64_t)max_bro_shape_.size();

    OP_CHECK_IF(rank_ > kMaxSupportedRank,
                OP_LOGE(ctx_->GetNodeName(), "ActsULQ: rank of x must be <= 8, but got %ld", rank_),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(!CheckBroadcastShape(normal_input_shapes_, normal_output_shapes_, rank_),
                OP_LOGE(ctx_->GetNodeName(), "check broadcast shape failed"), return ge::GRAPH_FAILED);

    int64_t x_elems = 0;
    if (!CalcXElemCount(ctx_->GetNodeName(), raw_input_shapes_[0], x_elems)) {
        return ge::GRAPH_FAILED;
    }
    is_empty_ = (x_elems == 0);

    return GRAPH_SUCCESS;
}

template <int64_t R>
ge::graphStatus ActsUlqTiling::DoTilingAndSet()
{
    auto* tiling = ctx_->GetTilingData<ActsUlqTilingData<R>>();
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, tiling);

    auto* compileInfo = static_cast<const ActsUlqCompileInfo*>(ctx_->GetCompileInfo());
    int64_t ub_per_core = (int64_t)compileInfo->ubSize;

    ge::DataType xDtype = ge::DT_UNDEFINED;
    if (!CheckClampDtypeMatch(ctx_, xDtype)) {
        return ge::GRAPH_FAILED;
    }
    bool is_fp16 = (xDtype == ge::DataType::DT_FLOAT16);
    int64_t phys_nodes = is_fp16 ? kTotalBufsFp16 : kPhysNodes;

    int64_t per_buf_bytes = (ub_per_core / phys_nodes) & ~31LL;

    if (is_empty_) {
        tiling->split.axis = 0;
        tiling->split.a_i = 0;
        tiling->split.a_o = 0;
        tiling->split.a_i_tail = 0;
        tiling->multicore.num_cores = 1;
        tiling->multicore.total_tiles = 0;
        tiling->multicore.tiles_main = 0;
        tiling->multicore.cores_tail = 0;
    } else {
        OP_CHECK_IF(!FindSplitAxis(max_bro_shape_, ub_per_core, phys_nodes, tiling->split),
                    OP_LOGE(ctx_->GetNodeName(), "ActsULQ: broadcast shape element count overflows int64"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(!MultiCoreSplit(max_bro_shape_, tiling->split, (int64_t)compileInfo->coreNum, tiling->multicore),
                    OP_LOGE(ctx_->GetNodeName(), "ActsULQ: tile count overflows int64"), return ge::GRAPH_FAILED);
    }
    tiling->per_buf_bytes = per_buf_bytes;
    tiling->per_buf_elems = per_buf_bytes / sizeof(float);

    int64_t num_in = (int64_t)normal_input_shapes_.size();
    int64_t num_out = (int64_t)normal_output_shapes_.size();
    std::vector<std::vector<int64_t>> in_strides(num_in), out_strides(num_out);
    for (int64_t i = 0; i < num_in; i++)
        PrecomputeStrides(normal_input_shapes_[i], in_strides[i]);
    for (int64_t i = 0; i < num_out; i++)
        PrecomputeStrides(normal_output_shapes_[i], out_strides[i]);

    tiling->rank = rank_;
    int64_t delta = R - rank_;

    for (int64_t d = 0; d < delta; d++)
        tiling->max_bro_shape[d] = 1;
    for (int64_t d = 0; d < rank_; d++)
        tiling->max_bro_shape[d + delta] = max_bro_shape_[d];

    tiling->split.axis += delta;

    tiling->num_inputs = num_in;
    tiling->num_outputs = num_out;

    for (int64_t i = 0; i < num_in; i++) {
        for (int64_t d = 0; d < delta; d++) {
            tiling->input_shapes[i][d] = 1;
            tiling->input_strides[i][d] = 0;
        }
        for (int64_t d = 0; d < rank_; d++) {
            tiling->input_shapes[i][d + delta] = normal_input_shapes_[i][d];
            tiling->input_strides[i][d + delta] = in_strides[i][d];
        }
    }
    for (int64_t i = num_in; i < kMaxInputSlots; i++)
        for (int64_t d = 0; d < R; d++) {
            tiling->input_shapes[i][d] = 1;
            tiling->input_strides[i][d] = 0;
        }

    for (int64_t i = 0; i < num_out; i++) {
        for (int64_t d = 0; d < delta; d++) {
            tiling->output_shapes[i][d] = 1;
            tiling->output_strides[i][d] = 0;
        }
        for (int64_t d = 0; d < rank_; d++) {
            tiling->output_shapes[i][d + delta] = normal_output_shapes_[i][d];
            tiling->output_strides[i][d + delta] = out_strides[i][d];
        }
    }
    for (int64_t i = num_out; i < kMaxOutputSlots; i++)
        for (int64_t d = 0; d < R; d++) {
            tiling->output_shapes[i][d] = 1;
            tiling->output_strides[i][d] = 0;
        }

    const gert::RuntimeAttrs* attrs = ctx_->GetAttrs();
    if (attrs != nullptr) {
        const bool* fixed_min_ptr = attrs->GetBool(0);
        tiling->fixed_min = (fixed_min_ptr != nullptr) ? static_cast<int64_t>(*fixed_min_ptr) : 0;
        const int64_t* num_bits_ptr = attrs->GetInt(1);
        tiling->num_bits = (num_bits_ptr != nullptr) ? *num_bits_ptr : 8;
    } else {
        tiling->fixed_min = 0;
        tiling->num_bits = 8;
    }
    if (!CheckNumBits(tiling->num_bits, ctx_->GetNodeName())) {
        return ge::GRAPH_FAILED;
    }

    ctx_->SetBlockDim(is_empty_ ? 1 : tiling->multicore.num_cores);
    LogTilingData<R>(ctx_->GetNodeName(), tiling);

    return GRAPH_SUCCESS;
}

ge::graphStatus ActsUlqTiling::RunTiling()
{
    ge::graphStatus ret = GetShapeInfo();
    if (ret != GRAPH_SUCCESS)
        return ret;

    int64_t mapped = (rank_ <= 4) ? 4 : 8;
    if (mapped == 4) {
        ret = DoTilingAndSet<4>();
        ctx_->SetTilingKey(GET_TPL_TILING_KEY(ACTS_ULQ_RANK_4));
    } else {
        ret = DoTilingAndSet<8>();
        ctx_->SetTilingKey(GET_TPL_TILING_KEY(ACTS_ULQ_RANK_8));
    }
    return ret;
}

static ge::graphStatus TilingFuncActsUlq(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin the tiling process for Arch35 architecture");
    ActsUlqTiling tiling(context);
    auto ret = tiling.RunTiling();
    if (ret != GRAPH_SUCCESS)
        return ret;
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = sysWorkspaceSize;
    return GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForActsUlq(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    auto compileInfo = context->GetCompiledInfo<ActsUlqCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto ap = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ap.GetCoreNumAiv();
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    OP_CHECK_IF(compileInfo->coreNum <= 0,
                OP_LOGE(context->GetNodeName(), "ActsULQ: invalid AIV core number %ld", (int64_t)compileInfo->coreNum),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(compileInfo->ubSize == 0, OP_LOGE(context->GetNodeName(), "ActsULQ: invalid UB size 0"),
                return ge::GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ActsULQ).Tiling(TilingFuncActsUlq).TilingParse<ActsUlqCompileInfo>(TilingPrepareForActsUlq);

} // namespace optiling
