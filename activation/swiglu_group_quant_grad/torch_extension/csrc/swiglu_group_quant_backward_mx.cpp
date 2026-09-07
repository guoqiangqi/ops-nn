/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#include <torch/extension.h>
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace activation {
namespace {
constexpr int64_t QUANT_DUAL_AXIS_MX = 5;
constexpr int64_t FP8_E4M3FN = 36;
constexpr int64_t FP8_E5M2 = 35;
constexpr int64_t MX_BLOCK = 32;

void CheckNpu(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), name, " must be defined");
    TORCH_CHECK(torch_npu::utils::is_npu(tensor), name, " must be on NPU");
}

bool IsInputType(at::ScalarType type)
{
    return type == at::kHalf || type == at::kBFloat16;
}

int64_t Product(at::IntArrayRef sizes, int64_t begin, int64_t end)
{
    int64_t result = 1;
    for (int64_t i = begin; i < end; ++i) {
        result *= sizes[i];
    }
    return result;
}

int64_t GetCompactScaleRows(const c10::optional<at::Tensor>& groupIndex, int64_t keep)
{
    if (!groupIndex.has_value() || !groupIndex->defined()) {
        return (keep + 63) / 64;
    }
    at::Tensor counts = groupIndex->to(at::kCPU).contiguous();
    const int64_t* data = counts.data_ptr<int64_t>();
    int64_t sum = 0;
    int64_t rows = 0;
    for (int64_t i = 0; i < counts.numel(); ++i) {
        TORCH_CHECK(data[i] >= 0, "group_index must contain non-negative group sizes");
        sum += data[i];
        rows += (data[i] + 63) / 64;
    }
    TORCH_CHECK(sum == keep, "sum(group_index) must equal the grad_y row count");
    return rows;
}
} // namespace

std::tuple<at::Tensor, c10::optional<at::Tensor>, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
swiglu_group_quant_backward_mx(
    const at::Tensor& gradY, const at::Tensor& x, const c10::optional<at::Tensor>& weight,
    const c10::optional<at::Tensor>& yOrigin, const c10::optional<at::Tensor>& groupIndex, double clampLimit,
    int64_t dim, double alpha, double bias, bool interleaved, int64_t quantMode, int64_t dstType,
    int64_t blockSize)
{
    CheckNpu(gradY, "grad_y");
    CheckNpu(x, "x");
    TORCH_CHECK(IsInputType(x.scalar_type()) && gradY.scalar_type() == x.scalar_type(),
                "quant_mode=5 MX path requires grad_y and x to have the same float16 or bfloat16 dtype; float32 MX quantization is not supported");
    TORCH_CHECK(x.dim() >= 1 && x.dim() <= 8 && x.numel() > 0 && gradY.numel() > 0,
                "x and grad_y must be non-empty tensors with rank in [1, 8]");
    int64_t normalizedDim = dim < 0 ? dim + x.dim() : dim;
    TORCH_CHECK(normalizedDim >= 0 && normalizedDim < x.dim(), "dim is out of range");
    int64_t cut = x.size(normalizedDim);
    int64_t after = Product(x.sizes(), normalizedDim + 1, x.dim());
    int64_t totalRows = Product(x.sizes(), 0, normalizedDim);
    TORCH_CHECK(cut > 0 && cut % 2 == 0, "x size at dim must be a positive even number");
    int64_t width = cut * after;
    int64_t hidden = width / 2;
    TORCH_CHECK(width % 64 == 0, "merged 2H width must be a multiple of 64");
    TORCH_CHECK(gradY.numel() % hidden == 0, "grad_y cannot be reshaped to [keep, H]");
    int64_t keep = gradY.numel() / hidden;
    TORCH_CHECK(keep >= 1 && keep <= totalRows, "grad_y row count must be in [1, T]");
    TORCH_CHECK(clampLimit == -1.0 || clampLimit > 0.0, "clamp_limit must be -1 or positive");
    TORCH_CHECK(alpha > 0.0, "alpha must be positive");
    TORCH_CHECK(!interleaved, "interleaved=true is not supported in this release");
    TORCH_CHECK(quantMode == QUANT_DUAL_AXIS_MX, "quant_mode must be 5");
    TORCH_CHECK(dstType == FP8_E5M2 || dstType == FP8_E4M3FN,
                "dst_type must be FLOAT8_E5M2(35) or FLOAT8_E4M3FN(36)");
    TORCH_CHECK(blockSize == 0 || blockSize == MX_BLOCK, "block_size must be 0 or 32");

    const bool hasWeight = weight.has_value() && weight->defined();
    const bool hasYOrigin = yOrigin.has_value() && yOrigin->defined();
    TORCH_CHECK(hasWeight == hasYOrigin, "weight and y_origin must be provided together");
    c10::optional<at::Tensor> weightContiguous = c10::nullopt;
    c10::optional<at::Tensor> yOriginContiguous = c10::nullopt;
    if (hasWeight) {
        CheckNpu(*weight, "weight");
        CheckNpu(*yOrigin, "y_origin");
        TORCH_CHECK(weight->scalar_type() == at::kFloat && weight->numel() == totalRows,
                    "weight must be float32 with T elements");
        TORCH_CHECK(yOrigin->scalar_type() == x.scalar_type() && yOrigin->numel() == gradY.numel(),
                    "y_origin must match grad_y dtype and element count");
        weightContiguous = weight->contiguous();
        yOriginContiguous = yOrigin->contiguous();
    }

    c10::optional<at::Tensor> groupContiguous = c10::nullopt;
    if (groupIndex.has_value() && groupIndex->defined()) {
        CheckNpu(*groupIndex, "group_index");
        TORCH_CHECK(groupIndex->scalar_type() == at::kLong && groupIndex->dim() == 1 && groupIndex->numel() > 0,
                    "group_index must be a non-empty 1D int64 tensor");
        groupContiguous = groupIndex->contiguous();
    } else {
        TORCH_CHECK(keep == totalRows, "without group_index, grad_y must cover all T rows");
    }

    at::Tensor gradYContiguous = gradY.contiguous();
    at::Tensor xContiguous = x.contiguous();
    at::Tensor gradX = at::zeros(x.sizes(), x.options());
    at::Tensor gradWeight = at::empty({0}, x.options().dtype(at::kFloat));
    if (hasWeight) {
        gradWeight = at::zeros(weight->sizes(), weight->options().dtype(at::kFloat));
    }

    const bool useE5M2 = dstType == FP8_E5M2;
    at::ScalarType fp8Type = useE5M2 ? at::ScalarType::Float8_e5m2 : at::ScalarType::Float8_e4m3fn;
    const auto fp8AclType = useE5M2 ? ACL_FLOAT8_E5M2 : ACL_FLOAT8_E4M3FN;
    int64_t scale2Rows = GetCompactScaleRows(groupContiguous, keep);
    at::Tensor y1 = at::empty({keep, width}, x.options().dtype(fp8Type));
    at::Tensor scale1 = at::empty({keep, (width + 63) / 64, 2},
                                  x.options().dtype(at::ScalarType::Float8_e8m0fnu));
    at::Tensor y2 = at::empty({keep, width}, x.options().dtype(fp8Type));
    at::Tensor scale2 = at::empty({scale2Rows, width, 2},
                                  x.options().dtype(at::ScalarType::Float8_e8m0fnu));

    TensorWrapper y1Wrapper = {y1, fp8AclType};
    TensorWrapper scale1Wrapper = {scale1, ACL_FLOAT8_E8M0};
    TensorWrapper y2Wrapper = {y2, fp8AclType};
    TensorWrapper scale2Wrapper = {scale2, ACL_FLOAT8_E8M0};
    ACLNN_CMD(aclnnSwigluGroupQuantGrad, gradYContiguous, xContiguous, weightContiguous,
              yOriginContiguous, groupContiguous, clampLimit, dim, alpha, bias, interleaved, quantMode, dstType,
              blockSize, gradX, gradWeight, y1Wrapper, scale1Wrapper, y2Wrapper, scale2Wrapper);

    c10::optional<at::Tensor> gradWeightOptional = hasWeight ? c10::optional<at::Tensor>(std::move(gradWeight)) :
                                                             c10::nullopt;
    return std::make_tuple(std::move(gradX), std::move(gradWeightOptional), std::move(y1), std::move(scale1),
                           std::move(y2), std::move(scale2));
}

} // namespace activation
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("swiglu_group_quant_backward_mx", &cann_ops_nn::activation::swiglu_group_quant_backward_mx,
          "SwigluGroupQuantGrad MX path on NPU");
}
