/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#include <torch/extension.h>
#include "aclnn_common.h"

namespace cann_ops_nn::activation {
namespace {
constexpr int64_t QUANT_NONE = -1;
constexpr int64_t QUANT_DUAL_AXIS_MX = 5;
constexpr int64_t FP8_E5M2 = 35;
constexpr int64_t FP8_E4M3FN = 36;
constexpr int64_t MX_BLOCK = 32;

void CheckNpu(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined() && torch_npu::utils::is_npu(tensor), name, " must be an NPU tensor");
}

int64_t Product(at::IntArrayRef sizes, int64_t end)
{
    int64_t result = 1;
    for (int64_t i = 0; i < end; ++i) { result *= sizes[i]; }
    return result;
}

int64_t CheckGroups(const c10::optional<at::Tensor>& groupIndex, int64_t rows, int64_t quantMode)
{
    if (!groupIndex.has_value() || !groupIndex->defined()) { return 0; }
    CheckNpu(*groupIndex, "group_index");
    TORCH_CHECK(groupIndex->scalar_type() == at::kLong && groupIndex->dim() == 1 && groupIndex->numel() > 0,
                "group_index must be a non-empty 1D int64 tensor");
    at::Tensor values = groupIndex->to(at::kCPU).contiguous();
    const int64_t* data = values.data_ptr<int64_t>();
    if (quantMode == QUANT_DUAL_AXIS_MX) {
        int64_t previous = 0;
        for (int64_t i = 0; i < values.numel(); ++i) {
            TORCH_CHECK(data[i] >= previous && data[i] <= rows,
                        "quant_mode=5 requires non-decreasing cumulative group_index values in [0, T]");
            previous = data[i];
        }
        TORCH_CHECK(previous == rows,
                    "quant_mode=5 requires the last cumulative group_index value to equal T");
    } else {
        int64_t sum = 0;
        for (int64_t i = 0; i < values.numel(); ++i) {
            TORCH_CHECK(data[i] >= 0, "quant_mode=-1 requires non-negative group counts");
            sum += data[i];
        }
        TORCH_CHECK(sum == rows, "quant_mode=-1 requires sum(group_index) to equal T");
    }
    return values.numel();
}
} // namespace

std::tuple<at::Tensor, c10::optional<at::Tensor>, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
swiglu_group_dual_quant_backward(
    const at::Tensor& gradY, const at::Tensor& x, const c10::optional<at::Tensor>& weight,
    const c10::optional<at::Tensor>& yOrigin, const c10::optional<at::Tensor>& groupIndex, double clampLimit,
    int64_t dim, double alpha, double bias, bool interleaved, int64_t quantMode, int64_t dstType,
    int64_t blockSize)
{
    CheckNpu(gradY, "grad_y");
    CheckNpu(x, "x");
    TORCH_CHECK(dim == -1, "only dim=-1 is supported");
    TORCH_CHECK(quantMode == QUANT_NONE || quantMode == QUANT_DUAL_AXIS_MX, "quant_mode must be -1 or 5");
    TORCH_CHECK(x.dim() >= 1 && x.dim() <= 8 && x.numel() > 0 && gradY.numel() > 0,
                "x and grad_y must be non-empty with rank in [1, 8]");
    TORCH_CHECK(gradY.scalar_type() == x.scalar_type(), "grad_y and x must have the same dtype");
    TORCH_CHECK(x.size(-1) > 0 && x.size(-1) % 2 == 0, "x last dimension must be positive and even");
    const int64_t totalRows = Product(x.sizes(), x.dim() - 1);
    const int64_t hidden = x.size(-1) / 2;
    TORCH_CHECK(gradY.numel() % hidden == 0, "grad_y cannot be reshaped to [keep, H]");
    const int64_t keep = gradY.numel() / hidden;
    TORCH_CHECK(keep == totalRows,
                "grad_y must cover every x row; quant_mode=5 group_index only groups MX quantization");
    TORCH_CHECK(clampLimit == -1.0 || clampLimit > 0.0, "clamp_limit must be -1 or positive");
    TORCH_CHECK(alpha > 0.0 && !interleaved, "alpha must be positive and interleaved must be false");
    TORCH_CHECK((dstType == FP8_E5M2 || dstType == FP8_E4M3FN) &&
                    (blockSize == 0 || blockSize == MX_BLOCK),
                "dst_type must be FLOAT8_E5M2(35) or FLOAT8_E4M3FN(36), block_size must be 0 or 32");
    if (quantMode == QUANT_DUAL_AXIS_MX) {
        TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                    "quant_mode=5 supports float16 and bfloat16");
        TORCH_CHECK(x.size(-1) % 64 == 0, "x last dimension must be a multiple of 64");
    }

    const bool hasWeight = weight.has_value() && weight->defined();
    TORCH_CHECK(hasWeight == (yOrigin.has_value() && yOrigin->defined()),
                "weight and y_origin must be provided together");
    c10::optional<at::Tensor> weightC = c10::nullopt;
    c10::optional<at::Tensor> yOriginC = c10::nullopt;
    if (hasWeight) {
        CheckNpu(*weight, "weight"); CheckNpu(*yOrigin, "y_origin");
        TORCH_CHECK(weight->scalar_type() == at::kFloat && weight->dim() == gradY.dim(),
                    "weight must be float32 and have the same rank as grad_y");
        for (int64_t i = 0; i < gradY.dim() - 1; ++i) {
            TORCH_CHECK(weight->size(i) == gradY.size(i),
                        "weight dimensions except the last must match grad_y");
        }
        TORCH_CHECK(weight->size(-1) == 1 && weight->numel() == totalRows,
                    "weight last dimension must be 1 and contain T elements");
        TORCH_CHECK(yOrigin->scalar_type() == x.scalar_type() &&
                        yOrigin->sizes().equals(gradY.sizes()),
                    "y_origin dtype and shape must match grad_y");
        weightC = weight->contiguous(); yOriginC = yOrigin->contiguous();
    }
    const int64_t groups = CheckGroups(groupIndex, totalRows, quantMode);
    c10::optional<at::Tensor> groupC = groups == 0 ? c10::nullopt : c10::optional<at::Tensor>(groupIndex->contiguous());

    at::Tensor gradYC = gradY.contiguous();
    at::Tensor xC = x.contiguous();
    at::Tensor gradX = at::zeros(x.sizes(), x.options());
    at::Tensor gradWeight = hasWeight ? at::zeros(weight->sizes(), weight->options()) :
                                          at::empty({0}, x.options().dtype(at::kFloat));
    const bool useE5M2 = dstType == FP8_E5M2;
    const auto fp8Type = useE5M2 ? at::ScalarType::Float8_e5m2 : at::ScalarType::Float8_e4m3fn;
    const auto fp8AclType = useE5M2 ? ACL_FLOAT8_E5M2 : ACL_FLOAT8_E4M3FN;
    auto fp8Options = x.options().dtype(fp8Type);
    auto scaleOptions = x.options().dtype(at::ScalarType::Float8_e8m0fnu);
    at::Tensor y1 = at::empty({0}, fp8Options), scale1 = at::empty({0}, scaleOptions);
    at::Tensor y2 = at::empty({0}, fp8Options), scale2 = at::empty({0}, scaleOptions);
    if (quantMode == QUANT_DUAL_AXIS_MX) {
        const int64_t width = x.size(-1);
        y1 = at::empty({keep, width}, fp8Options);
        scale1 = at::empty({keep, (width + 63) / 64, 2}, scaleOptions);
        y2 = at::empty({keep, width}, fp8Options);
        const int64_t scale2Rows = groups == 0 ? (totalRows + 63) / 64 : totalRows / 64 + groups;
        scale2 = at::empty({scale2Rows, width, 2}, scaleOptions);
    }
    TensorWrapper y1W = {y1, fp8AclType}; TensorWrapper s1W = {scale1, ACL_FLOAT8_E8M0};
    TensorWrapper y2W = {y2, fp8AclType}; TensorWrapper s2W = {scale2, ACL_FLOAT8_E8M0};
    ACLNN_CMD(aclnnSwigluGroupDualQuantBackward, gradYC, xC, weightC, yOriginC, groupC,
              clampLimit, dim, alpha, bias, interleaved, quantMode, dstType, blockSize,
              gradX, gradWeight, y1W, s1W, y2W, s2W);
    c10::optional<at::Tensor> gradWeightOut = hasWeight ? c10::optional<at::Tensor>(gradWeight) : c10::nullopt;
    return {gradX, gradWeightOut, y1, scale1, y2, scale2};
}
} // namespace cann_ops_nn::activation

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("swiglu_group_dual_quant_backward", &cann_ops_nn::activation::swiglu_group_dual_quant_backward,
          "SwigluGroupDualQuantBackward on NPU");
}
