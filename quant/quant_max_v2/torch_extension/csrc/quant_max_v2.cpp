/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#include <torch/extension.h>
#include "aclnnop/aclnn_quant_max_v2.h"
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace quant {

std::tuple<at::Tensor, at::Tensor, c10::optional<at::Tensor>> quant_max(
    const at::Tensor& x, const c10::optional<at::Tensor>& scale,
    const c10::optional<at::Tensor>& group_list, c10::string_view round_mode,
    int64_t dst_type, double dst_type_max)
{
    TORCH_CHECK(x.defined() && x.device().type() == at::kPrivateUse1, "x must be on NPU");
    TORCH_CHECK(x.dim() >= 2 && x.dim() <= 8, "x rank must be 2..8");
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                x.scalar_type() == at::kBFloat16, "unsupported x dtype");
    const bool has_scale = scale.has_value() && scale->defined();
    const bool has_group = group_list.has_value() && group_list->defined();
    const int64_t groups = has_group ? group_list->numel() : 1;
    TORCH_CHECK(groups >= 1 && groups <= 384, "group count must be 1..384");
    if (has_scale) {
        TORCH_CHECK(scale->device() == x.device() && scale->scalar_type() == at::kFloat &&
                    scale->dim() == 1 && scale->numel() == groups,
                    "scale must be float32 [num_groups] on the same NPU; values multiply x");
    }
    if (has_group) {
        TORCH_CHECK(group_list->device() == x.device() && group_list->scalar_type() == at::kLong &&
                    group_list->dim() == 1, "group_list must be int64 [num_groups] on the same NPU");
    }
    TORCH_CHECK(dst_type == 34 || dst_type == 35 || dst_type == 36, "unsupported dst_type");
    TORCH_CHECK((dst_type == 34 && (round_mode == "round" || round_mode == "hybrid")) ||
                (dst_type != 34 && round_mode == "rint"), "round_mode does not match dst_type");
    const double dst_type_max_limit = dst_type == 35 ? 57344.0 : (dst_type == 36 ? 448.0 : 32768.0);
    TORCH_CHECK(dst_type_max > 0.0 && dst_type_max <= dst_type_max_limit, "invalid dst_type_max");

    const at::ScalarType y_dtype = dst_type == 34 ? at::kByte :
                                   dst_type == 35 ? at::ScalarType::Float8_e5m2 :
                                                    at::ScalarType::Float8_e4m3fn;
    const aclDataType acl_y_dtype = dst_type == 34 ? ACL_HIFLOAT8 :
                                    dst_type == 35 ? ACL_FLOAT8_E5M2 : ACL_FLOAT8_E4M3FN;
    at::Tensor y = at::empty(x.sizes(), x.options().dtype(y_dtype));
    // amax is a mandatory output; y_scale only exists in dynamic (scale-less) mode.
    at::Tensor amax = at::empty({groups}, x.options());
    c10::optional<at::Tensor> y_scale = has_scale ? c10::nullopt :
        c10::optional<at::Tensor>(at::empty({groups}, x.options().dtype(at::kFloat)));
    TensorWrapper y_wrapper = {y, acl_y_dtype};
    TensorWrapper amax_wrapper = {amax, x.scalar_type() == at::kHalf ? ACL_FLOAT16 :
                                        x.scalar_type() == at::kBFloat16 ? ACL_BFLOAT16 : ACL_FLOAT};
    char* round_mode_ptr = const_cast<char*>(round_mode.data());
    float dst_type_max_f32 = static_cast<float>(dst_type_max);
    ACLNN_CMD(aclnnQuantMaxV2, x, scale, group_list,
              round_mode_ptr, dst_type, dst_type_max_f32, y_wrapper, amax_wrapper, y_scale);
    return std::make_tuple(std::move(y), std::move(amax), std::move(y_scale));
}

} // namespace quant
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("quant_max", &cann_ops_nn::quant::quant_max, "QuantMaxV2 on NPU");
}
