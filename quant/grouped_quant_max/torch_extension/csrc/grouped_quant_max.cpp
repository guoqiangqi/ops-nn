/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#include <torch/extension.h>
#include "aclnnop/aclnn_grouped_quant_max.h"
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace quant {

std::tuple<at::Tensor, at::Tensor> grouped_quant_max_v1(
    const at::Tensor& x, const at::Tensor& scale, const c10::optional<at::Tensor>& group_list,
    c10::string_view round_mode, int64_t dst_type)
{
    TORCH_CHECK(x.defined() && x.device().type() == at::kPrivateUse1, "x must be on NPU");
    const bool has_group = group_list.has_value() && group_list->defined();
    const int64_t groups = has_group ? group_list->numel() : 1;
    const at::ScalarType y_dtype = dst_type == 34 ? at::kByte :
                                   dst_type == 35 ? at::ScalarType::Float8_e5m2 :
                                                    at::ScalarType::Float8_e4m3fn;
    const aclDataType acl_y_dtype = dst_type == 34 ? ACL_HIFLOAT8 :
                                    dst_type == 35 ? ACL_FLOAT8_E5M2 : ACL_FLOAT8_E4M3FN;
    at::Tensor y = at::empty(x.sizes(), x.options().dtype(y_dtype));
    at::Tensor amax = at::empty({groups}, x.options());
    TensorWrapper y_wrapper = {y, acl_y_dtype};
    char* round_mode_ptr = const_cast<char*>(round_mode.data());
    ACLNN_CMD(aclnnGroupedQuantMax, x, scale, group_list, round_mode_ptr, dst_type, y_wrapper, amax);
    return std::make_tuple(std::move(y), std::move(amax));
}

} // namespace quant
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("grouped_quant_max_v1", &cann_ops_nn::quant::grouped_quant_max_v1,
          "GroupedQuantMax (V1) static quantization on NPU, benchmarking binding");
}
