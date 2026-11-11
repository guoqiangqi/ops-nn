/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#include <torch/extension.h>
#include "aclnnop/aclnn_grouped_quant_max_v2.h"
#include "aclnn_common.h"
#include <mutex>
#include <unordered_map>

namespace cann_ops_nn {
namespace quant {

namespace {
// group_list values only change when the tensor is rebuilt or modified in
// place; both are captured by (impl ptr, data ptr, version, numel). A cache
// hit skips the per-call synchronous D2H copy that dominates grouped-call
// host time (P1-5). The guard is defense-in-depth: a miss simply revalidates.
struct GroupListKey {
    const void* impl;
    const void* data;
    uint32_t version;
    int64_t numel;
    bool operator==(const GroupListKey& other) const {
        return impl == other.impl && data == other.data && version == other.version &&
               numel == other.numel;
    }
};

struct GroupListKeyHash {
    size_t operator()(const GroupListKey& key) const {
        auto h = std::hash<const void*>{};
        return h(key.impl) ^ (h(key.data) << 1) ^ (static_cast<size_t>(key.version) << 17) ^
               (static_cast<size_t>(key.numel) << 3);
    }
};

std::mutex g_group_list_mu;
std::unordered_map<GroupListKey, bool, GroupListKeyHash> g_group_list_validated;

bool group_list_already_validated(const at::Tensor& tensor) {
    const auto* impl = tensor.unsafeGetTensorImpl();
    GroupListKey key{impl, tensor.const_data_ptr(), impl->version_counter().current_version(), tensor.numel()};
    std::lock_guard<std::mutex> guard(g_group_list_mu);
    return g_group_list_validated.find(key) != g_group_list_validated.end();
}

void mark_group_list_validated(const at::Tensor& tensor) {
    const auto* impl = tensor.unsafeGetTensorImpl();
    GroupListKey key{impl, tensor.const_data_ptr(), impl->version_counter().current_version(), tensor.numel()};
    std::lock_guard<std::mutex> guard(g_group_list_mu);
    if (g_group_list_validated.size() > 4096) {
        g_group_list_validated.clear();
    }
    g_group_list_validated.emplace(key, true);
}
} // namespace

std::tuple<at::Tensor, c10::optional<at::Tensor>, at::Tensor> quant_max(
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
        if (!group_list_already_validated(*group_list)) {
            // group_list holds cumulative end rows on dim-0: each value in
            // [0, x.size(0)], non-decreasing (equal neighbors mean an empty
            // group), and the last value must cover all rows.
            at::Tensor groupHost = group_list->cpu();
            const int64_t* ends = groupHost.data_ptr<int64_t>();
            const int64_t rows = x.size(0);
            for (int64_t i = 0; i < groups; ++i) {
                TORCH_CHECK(ends[i] >= 0 && ends[i] <= rows,
                            "group_list[", i, "]=", ends[i], " is out of range [0, ", rows, "]");
                TORCH_CHECK(i == 0 || ends[i] >= ends[i - 1],
                            "group_list must be non-decreasing (cumulative end rows): group_list[", i,
                            "]=", ends[i], " < group_list[", i - 1, "]=", ends[i - 1]);
            }
            TORCH_CHECK(ends[groups - 1] == rows,
                        "the last element of group_list must equal x.shape[0]: got ", ends[groups - 1],
                        ", expected ", rows);
            mark_group_list_validated(*group_list);
        }
    }
    TORCH_CHECK(dst_type == 34 || dst_type == 35 || dst_type == 36, "unsupported dst_type");
    TORCH_CHECK((dst_type == 34 && (round_mode == "round" || round_mode == "hybrid")) ||
                (dst_type != 34 && round_mode == "rint"), "round_mode does not match dst_type");
    TORCH_CHECK(dst_type_max >= 0.0 && dst_type_max <= 32768.0, "invalid dst_type_max");

    const at::ScalarType y_dtype = dst_type == 34 ? at::kByte :
                                   dst_type == 35 ? at::ScalarType::Float8_e5m2 :
                                                    at::ScalarType::Float8_e4m3fn;
    const aclDataType acl_y_dtype = dst_type == 34 ? ACL_HIFLOAT8 :
                                    dst_type == 35 ? ACL_FLOAT8_E5M2 : ACL_FLOAT8_E4M3FN;
    at::Tensor y = at::empty(x.sizes(), x.options().dtype(y_dtype));
    // amax is a mandatory output with shape [num_groups].
    at::Tensor amax = at::empty({groups}, x.options());
    c10::optional<at::Tensor> y_scale = has_scale ? c10::nullopt :
        c10::optional<at::Tensor>(at::empty({groups}, x.options().dtype(at::kFloat)));
    TensorWrapper y_wrapper = {y, acl_y_dtype};
    char* round_mode_ptr = const_cast<char*>(round_mode.data());
    float dst_type_max_f32 = static_cast<float>(dst_type_max);
    ACLNN_CMD(aclnnGroupedQuantMaxV2, x, scale, group_list,
              round_mode_ptr, dst_type, dst_type_max_f32, y_wrapper, amax, y_scale);
    return std::make_tuple(std::move(y), std::move(y_scale), std::move(amax));
}

} // namespace quant
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("quant_max", &cann_ops_nn::quant::quant_max,
          "GroupedQuantMaxV2 quantization operator on NPU (static/dynamic per-group quant to FP8)");
}
