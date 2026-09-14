/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#include <torch/extension.h>
#include "aclnn_common.h"

namespace cann_ops_nn::activation {
namespace {
constexpr int64_t QUANT_DUAL_AXIS_MX = 1;
constexpr int64_t FP8_E5M2 = 35;
constexpr int64_t FP8_E4M3FN = 36;
constexpr int64_t MX_BLOCK = 32;

void CheckNpu(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined() && torch_npu::utils::is_npu(tensor),
                name, " must be an NPU tensor");
}

int64_t Product(at::IntArrayRef sizes, int64_t end)
{
    int64_t result = 1;
    for (int64_t i = 0; i < end; ++i) {
        result *= sizes[i];
    }
    return result;
}

int64_t CheckGroups(const c10::optional<at::Tensor>& groupIndex, int64_t rows)
{
    if (!groupIndex.has_value() || !groupIndex->defined()) {
        return 0;
    }
    CheckNpu(*groupIndex, "group_index");
    TORCH_CHECK(groupIndex->scalar_type() == at::kLong && groupIndex->dim() == 1 &&
                    groupIndex->numel() > 0,
                "group_index must be a non-empty 1D int64 tensor");
    at::Tensor values = groupIndex->to(at::kCPU).contiguous();
    const int64_t* data = values.data_ptr<int64_t>();
    int64_t previous = 0;
    for (int64_t i = 0; i < values.numel(); ++i) {
        TORCH_CHECK(data[i] > previous && data[i] <= rows,
                    "group_index must contain strictly increasing cumulative endpoints in (0, T]");
        previous = data[i];
    }
    TORCH_CHECK(previous == rows,
                "the last cumulative group_index value must equal T");
    return values.numel();
}
} // namespace

std::vector<at::Tensor> swiglu_group_dual_quant_backward(
    const at::Tensor& gradY,
    const at::Tensor& x,
    const c10::optional<at::Tensor>& weight,
    const c10::optional<at::Tensor>& yOrigin,
    const c10::optional<at::Tensor>& groupIndex,
    double clampLimit,
    int64_t dim,
    double alpha,
    double bias,
    bool interleaved,
    int64_t quantMode,
    int64_t dstType,
    int64_t blockSize)
{
    CheckNpu(gradY, "grad_y");
    CheckNpu(x, "x");
    TORCH_CHECK(dim == -1, "only dim=-1 is supported");
    TORCH_CHECK(quantMode == QUANT_DUAL_AXIS_MX, "quant_mode must be 1");
    TORCH_CHECK(x.dim() >= 1 && x.dim() <= 8 && x.numel() > 0 && gradY.numel() > 0,
                "x and grad_y must be non-empty with rank in [1, 8]");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "x must be float16 or bfloat16");
    TORCH_CHECK(gradY.scalar_type() == x.scalar_type(),
                "grad_y and x must have the same dtype");
    TORCH_CHECK(x.size(-1) > 0 && x.size(-1) % 64 == 0,
                "x last dimension must be a positive multiple of 64");

    const int64_t totalRows = Product(x.sizes(), x.dim() - 1);
    const int64_t hidden = x.size(-1) / 2;
    TORCH_CHECK(gradY.numel() == totalRows * hidden,
                "grad_y must have T * H elements and cover every x row");
    TORCH_CHECK(clampLimit == -1.0 || clampLimit > 0.0,
                "clamp_limit must be -1 or positive");
    TORCH_CHECK(alpha > 0.0 && !interleaved,
                "alpha must be positive and interleaved must be false");
    TORCH_CHECK((dstType == FP8_E5M2 || dstType == FP8_E4M3FN) &&
                    (blockSize == 0 || blockSize == MX_BLOCK),
                "dst_type must be FLOAT8_E5M2(35) or FLOAT8_E4M3FN(36), "
                "block_size must be 0 or 32");

    const int64_t groups = CheckGroups(groupIndex, totalRows);
    const bool hasGroup = groups > 0;
    const bool hasWeight = weight.has_value() && weight->defined();
    const bool hasYOrigin = yOrigin.has_value() && yOrigin->defined();
    TORCH_CHECK(hasWeight == hasYOrigin,
                "weight and y_origin must be provided together");
    TORCH_CHECK(hasGroup || (!hasWeight && !hasYOrigin),
                "weight and y_origin must be None when group_index is None");

    c10::optional<at::Tensor> weightC = c10::nullopt;
    c10::optional<at::Tensor> yOriginC = c10::nullopt;
    if (hasWeight) {
        CheckNpu(*weight, "weight");
        CheckNpu(*yOrigin, "y_origin");
        TORCH_CHECK(weight->scalar_type() == at::kFloat &&
                        weight->dim() == gradY.dim(),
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
        weightC = weight->contiguous();
        yOriginC = yOrigin->contiguous();
    }

    c10::optional<at::Tensor> groupC =
        hasGroup ? c10::optional<at::Tensor>(groupIndex->contiguous()) : c10::nullopt;
    at::Tensor gradYC = gradY.contiguous();
    at::Tensor xC = x.contiguous();

    const bool useE5M2 = dstType == FP8_E5M2;
    const auto fp8Type =
        useE5M2 ? at::ScalarType::Float8_e5m2 : at::ScalarType::Float8_e4m3fn;
    const auto fp8AclType = useE5M2 ? ACL_FLOAT8_E5M2 : ACL_FLOAT8_E4M3FN;
    auto fp8Options = x.options().dtype(fp8Type);
    auto scaleOptions = x.options().dtype(at::ScalarType::Float8_e8m0fnu);
    const int64_t width = x.size(-1);

    at::Tensor y1 = at::empty({totalRows, width}, fp8Options);
    at::Tensor scale1 =
        at::empty({totalRows, (width + 63) / 64, 2}, scaleOptions);
    at::Tensor y2 = at::empty({totalRows, width}, fp8Options);
    const int64_t scale2Rows =
        hasGroup ? totalRows / 64 + groups : (totalRows + 63) / 64;
    at::Tensor scale2 = at::empty({scale2Rows, width, 2}, scaleOptions);
    at::Tensor gradWeight =
        at::empty({0}, x.options().dtype(at::kFloat));
    c10::optional<at::Tensor> gradWeightOut = c10::nullopt;
    if (hasWeight) {
        gradWeight = at::empty(weight->sizes(), weight->options());
        gradWeightOut = gradWeight;
    }

    TensorWrapper y1W = {y1, fp8AclType};
    TensorWrapper scale1W = {scale1, ACL_FLOAT8_E8M0};
    TensorWrapper y2W = {y2, fp8AclType};
    TensorWrapper scale2W = {scale2, ACL_FLOAT8_E8M0};
    ACLNN_CMD(aclnnSwigluGroupQuantGradWithDualAxis,
              gradYC, xC, weightC, yOriginC, groupC,
              clampLimit, dim, alpha, bias, interleaved,
              quantMode, dstType, blockSize,
              y1W, scale1W, y2W, scale2W, gradWeightOut);

    std::vector<at::Tensor> outputs = {y1, scale1, y2, scale2};
    if (hasGroup) {
        outputs.emplace_back(gradWeight);
    }
    return outputs;
}
} // namespace cann_ops_nn::activation

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("swiglu_group_dual_quant_backward",
          &cann_ops_nn::activation::swiglu_group_dual_quant_backward,
          "SwigluGroupQuantGradWithDualAxis on NPU");
}
