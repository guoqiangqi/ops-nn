// soft_margin_loss_grad Tiling — arch35 实现
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/tensor.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../../op_kernel/arch35/soft_margin_loss_grad_tiling_struct.h"
#include "../../op_kernel/arch35/soft_margin_loss_grad_struct.h"
#include <algorithm>
#include <sstream>

using namespace ge;

namespace soft_margin_loss_grad {

// PadAndSqueeze: 归一化广播 shape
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

// FindSplitAxis: UB 切分
// 关键约束：始终选择最内维（rank-1）作为切分轴，确保 inner_count=1。
// 这样广播 split axis 的 V-pipe 复制操作（Adds/Duplicate）的目标地址
// 始终是 32 字节对齐的（s * inner_count = s * 1 = s，每个元素 4 字节时
// 需要 s 是 8 的倍数；但 Duplicate(buf, val, count) 从 buf[0] 开始，
// 始终对齐）。
// 当最内维太大无法放入 UB 时，在最内维上切分，inner_count 仍然 = 1。
bool FindSplitAxis(const std::vector<int64_t>& max_bro_shape,
    int64_t dtype_size, int64_t ub_per_core, int64_t phys_nodes, SplitResult& out)
{
    int64_t per_buf_bytes = (ub_per_core / phys_nodes) & ~31LL;
    int64_t per_buf_elems = per_buf_bytes / sizeof(float);  // 永远除以 sizeof(float32)
    int64_t rank = (int64_t)max_bro_shape.size();

    // 始终使用最内维作为切分轴，保证 inner_count = 1
    int64_t k = rank - 1;
    if (max_bro_shape[k] > per_buf_elems) {
        // 最内维太大，需要切分
        out.axis = k;
        out.a_i = per_buf_elems;
        out.a_o = (max_bro_shape[k] + out.a_i - 1) / out.a_i;
        int64_t rem = max_bro_shape[k] % out.a_i;
        out.a_i_tail = (rem == 0) ? out.a_i : rem;
    } else {
        // 最内维可以放入 UB
        out.axis = k;
        out.a_i = max_bro_shape[k];
        out.a_o = 1;
        out.a_i_tail = max_bro_shape[k];
    }
    return true;
}

// MultiCoreSplit: 多核切分
bool MultiCoreSplit(const std::vector<int64_t>& max_bro_shape,
    const SplitResult& ub_split, int64_t max_cores, MultiCoreResult& out)
{
    int64_t k = ub_split.axis, outer_prod = 1;
    for (int64_t j = 0; j < k; j++) outer_prod *= max_bro_shape[j];
    out.total_tiles = outer_prod * ub_split.a_o;
    out.num_cores   = (out.total_tiles < max_cores) ? out.total_tiles : max_cores;
    if (out.num_cores <= 0) {
        out.num_cores = 1;
        out.total_tiles = 1;
    }
    out.tiles_main  = out.total_tiles / out.num_cores;
    out.cores_tail  = out.total_tiles % out.num_cores;
    return true;
}

// 地址偏移计算（输入/输出共用）
bool PrecomputeStrides(const std::vector<int64_t>& s, std::vector<int64_t>& strides) {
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

} // namespace soft_margin_loss_grad

// ============================================================
// Tiling 主线
// ============================================================
namespace optiling {

using namespace soft_margin_loss_grad;

// 数据输入数量（不含 cof 输入）
static constexpr size_t kDataInputs = 3;

static std::string Arr2String(const int64_t* arr, int64_t n)
{
    std::ostringstream oss;
    oss << "[";
    if (n > 0) {
        for (int64_t i = 0; i < n - 1; ++i) oss << arr[i] << ",";
        oss << arr[n - 1];
    }
    oss << "]";
    return oss.str();
}

struct SoftMarginLossGradCompileInfo {
    uint64_t coreNum;
    uint64_t ubSize;
};

static ge::graphStatus TilingPrepareForSoftMarginLossGrad(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    auto compileInfo = context->GetCompiledInfo<SoftMarginLossGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto ap = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ap.GetCoreNumAiv();
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    // 仅采集平台 compile info；cof 在 TilingFunc 内按 reduction(0 none/1 mean/2 sum) 直接计算。
    return GRAPH_SUCCESS;
}

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    static const gert::Shape g_vec_1_shape = {1};
    if (in_shape.GetDimNum() == 0) return g_vec_1_shape;
    return in_shape;
}

static ge::graphStatus SoftMarginLossGradTilingFunc(gert::TilingContext* context)
{
    auto compileInfo = reinterpret_cast<const SoftMarginLossGradCompileInfo*>(context->GetCompileInfo());

    // Fallback: if TilingParse was not called (e.g. Nnopbase ACLNN path),
    // compute compileInfo locally from platform info.
    SoftMarginLossGradCompileInfo localCompileInfo;
    if (compileInfo == nullptr) {
        fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
        OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
        auto ap = platform_ascendc::PlatformAscendC(platformInfo);
        localCompileInfo.coreNum = ap.GetCoreNumAiv();
        ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, localCompileInfo.ubSize);
        compileInfo = &localCompileInfo;
    }

    // 1. 获取输入 shape（3 个输入 + 1 个输出）
    std::vector<std::vector<int64_t>> raw_input_shapes;
    std::vector<std::vector<int64_t>> raw_output_shapes;
    size_t totalInputs = context->GetComputeNodeInfo()->GetInputsNum();
    for (size_t i = 0; i < totalInputs; ++i) {
        auto shape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, shape);
        gert::Shape s = EnsureNotScalar(shape->GetStorageShape());
        std::vector<int64_t> dims;
        for (size_t d = 0; d < s.GetDimNum(); ++d) dims.push_back(s.GetDim(d));
        raw_input_shapes.push_back(dims);
    }
    for (size_t i = 0; i < context->GetComputeNodeInfo()->GetOutputsNum(); ++i) {
        auto shape = context->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, shape);
        gert::Shape s = EnsureNotScalar(shape->GetStorageShape());
        std::vector<int64_t> dims;
        for (size_t d = 0; d < s.GetDimNum(); ++d) dims.push_back(s.GetDim(d));
        raw_output_shapes.push_back(dims);
    }

    // 2. reduction 属性：从 Attr 读取（0 none / 1 mean / 2 sum），默认 1=mean。
    //    cof = mean→1/out_numel, none/sum→1（与目标 op_api L2 string 契约语义一致）。
    int64_t reduction = 1;  // 默认 mean
    auto attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > 0) {
        const int64_t* redPtr = attrs->GetInt(0);
        if (redPtr != nullptr) reduction = *redPtr;
    }
    float cof = 1.0f;

    // 3. PadAndSqueeze
    std::vector<int64_t> max_bro_shape;
    std::vector<std::vector<int64_t>> normal_input_shapes, normal_output_shapes;
    PadAndSqueeze(raw_input_shapes, raw_output_shapes,
                  max_bro_shape, normal_input_shapes, normal_output_shapes);
    int64_t rank = (int64_t)max_bro_shape.size();

    // 4. 计算总元素数（用于 cof），带溢出保护
    int64_t totalElems = 1;
    for (auto d : max_bro_shape) {
        if (d > 0 && totalElems > INT64_MAX / d) {
            totalElems = INT64_MAX;
            break;
        }
        totalElems *= d;
    }

    // 获取 dtype
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    uint32_t dTypeX = static_cast<uint32_t>(dataType);

    // 空 Tensor 短路
    if (totalElems == 0) {
        context->SetBlockDim(1);
        ASCENDC_TPL_SEL_PARAM(context, dTypeX, static_cast<uint32_t>(SOFT_MARGIN_LOSS_GRAD_RANK_4));
        size_t* workspaces = context->GetWorkspaceSizes(1);
        workspaces[0] = 16 * 1024 * 1024;
        return GRAPH_SUCCESS;
    }

    // 5. UB / 多核切分
    int64_t ub_per_core = (int64_t)compileInfo->ubSize;
    int64_t per_buf_bytes = (ub_per_core / kPhysNodes) & ~31LL;

    SplitResult split;
    FindSplitAxis(max_bro_shape, sizeof(float), ub_per_core, kPhysNodes, split);

    MultiCoreResult multicore;
    MultiCoreSplit(max_bro_shape, split, (int64_t)compileInfo->coreNum, multicore);

    // 6. cof 系数：mean→1/out_numel，none/sum→1（cof 直接正确，不再依赖 L2 后处理）
    cof = (reduction == 1 && totalElems > 0) ? (1.0f / (float)totalElems) : 1.0f;

    // 7. 填充 TilingData
    int64_t mapped = (rank <= 4) ? 4 : 8;

    int64_t num_in  = (int64_t)normal_input_shapes.size();
    int64_t num_out = (int64_t)normal_output_shapes.size();
    std::vector<std::vector<int64_t>> in_strides(num_in), out_strides(num_out);
    for (int64_t i = 0; i < num_in; i++) PrecomputeStrides(normal_input_shapes[i], in_strides[i]);
    for (int64_t i = 0; i < num_out; i++) PrecomputeStrides(normal_output_shapes[i], out_strides[i]);

    // Input order: OpDef 顺序 gradOutput(0), self(1), target(2)
    // Kernel 入口 ins[3] = {grad_out, x, y} 与 OpDef 一致
    // Kernel 使用 IN_GRAD=0, IN_X=1, IN_Y=2 匹配此顺序

    ge::graphStatus ret = GRAPH_SUCCESS;
    if (mapped == 4) {
        constexpr int64_t R = 4;
        auto* tiling = context->GetTilingData<SoftMarginLossGradTilingData<R>>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        tiling->split = split;
        tiling->multicore = multicore;
        tiling->per_buf_bytes = per_buf_bytes;
        tiling->reduction = reduction;
        tiling->cof = cof;
        tiling->total_elems = totalElems;
        int64_t delta = R - rank;
        tiling->rank = rank;
        for (int64_t d = 0; d < delta; d++) tiling->max_bro_shape[d] = 1;
        for (int64_t d = 0; d < rank; d++) tiling->max_bro_shape[d + delta] = max_bro_shape[d];
        tiling->split.axis += delta;
        tiling->num_inputs  = num_in;
        tiling->num_outputs = num_out;
        for (int64_t i = 0; i < num_in; i++) {
            for (int64_t d = 0; d < delta; d++) { tiling->input_shapes[i][d] = 1; tiling->input_strides[i][d] = 0; }
            for (int64_t d = 0; d < rank; d++) { tiling->input_shapes[i][d + delta] = normal_input_shapes[i][d]; tiling->input_strides[i][d + delta] = in_strides[i][d]; }
        }
        for (int64_t i = num_in; i < kMaxInputSlots; i++)
            for (int64_t d = 0; d < R; d++) { tiling->input_shapes[i][d] = 1; tiling->input_strides[i][d] = 0; }
        for (int64_t i = 0; i < num_out; i++) {
            for (int64_t d = 0; d < delta; d++) { tiling->output_shapes[i][d] = 1; tiling->output_strides[i][d] = 0; }
            for (int64_t d = 0; d < rank; d++) { tiling->output_shapes[i][d + delta] = normal_output_shapes[i][d]; tiling->output_strides[i][d + delta] = out_strides[i][d]; }
        }
        for (int64_t i = num_out; i < kMaxOutputSlots; i++)
            for (int64_t d = 0; d < R; d++) { tiling->output_shapes[i][d] = 1; tiling->output_strides[i][d] = 0; }
        context->SetBlockDim(tiling->multicore.num_cores);
        ASCENDC_TPL_SEL_PARAM(context, dTypeX, static_cast<uint32_t>(SOFT_MARGIN_LOSS_GRAD_RANK_4));
    } else {
        constexpr int64_t R = 8;
        auto* tiling = context->GetTilingData<SoftMarginLossGradTilingData<R>>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        tiling->split = split;
        tiling->multicore = multicore;
        tiling->per_buf_bytes = per_buf_bytes;
        tiling->reduction = reduction;
        tiling->cof = cof;
        tiling->total_elems = totalElems;
        int64_t delta = R - rank;
        tiling->rank = rank;
        for (int64_t d = 0; d < delta; d++) tiling->max_bro_shape[d] = 1;
        for (int64_t d = 0; d < rank; d++) tiling->max_bro_shape[d + delta] = max_bro_shape[d];
        tiling->split.axis += delta;
        tiling->num_inputs  = num_in;
        tiling->num_outputs = num_out;
        for (int64_t i = 0; i < num_in; i++) {
            for (int64_t d = 0; d < delta; d++) { tiling->input_shapes[i][d] = 1; tiling->input_strides[i][d] = 0; }
            for (int64_t d = 0; d < rank; d++) { tiling->input_shapes[i][d + delta] = normal_input_shapes[i][d]; tiling->input_strides[i][d + delta] = in_strides[i][d]; }
        }
        for (int64_t i = num_in; i < kMaxInputSlots; i++)
            for (int64_t d = 0; d < R; d++) { tiling->input_shapes[i][d] = 1; tiling->input_strides[i][d] = 0; }
        for (int64_t i = 0; i < num_out; i++) {
            for (int64_t d = 0; d < delta; d++) { tiling->output_shapes[i][d] = 1; tiling->output_strides[i][d] = 0; }
            for (int64_t d = 0; d < rank; d++) { tiling->output_shapes[i][d + delta] = normal_output_shapes[i][d]; tiling->output_strides[i][d + delta] = out_strides[i][d]; }
        }
        for (int64_t i = num_out; i < kMaxOutputSlots; i++)
            for (int64_t d = 0; d < R; d++) { tiling->output_shapes[i][d] = 1; tiling->output_strides[i][d] = 0; }
        context->SetBlockDim(tiling->multicore.num_cores);
        ASCENDC_TPL_SEL_PARAM(context, dTypeX, static_cast<uint32_t>(SOFT_MARGIN_LOSS_GRAD_RANK_8));
    }

    size_t* workspaces = context->GetWorkspaceSizes(1);
    workspaces[0] = 16 * 1024 * 1024;
    return ret;
}

IMPL_OP_OPTILING(SoftMarginLossGrad)
    .Tiling(SoftMarginLossGradTilingFunc)
    .TilingParse<SoftMarginLossGradCompileInfo>(TilingPrepareForSoftMarginLossGrad);
    // 注意: 不配置 TilingInputsDataDependency，cof 值由 Kernel 直接从 GM 读取
    // Tiling 函数使用 fallback 逻辑计算 cof（当 GetInputTensor(3)->GetData() 返回 nullptr 时）

} // namespace optiling
