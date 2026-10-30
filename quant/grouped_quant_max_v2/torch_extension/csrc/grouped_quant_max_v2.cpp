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

constexpr int64_t MAX_GROUP_NUM = 384;
constexpr double DST_TYPE_MAX_LIMIT = 32768.0;
namespace quant {

namespace {
// groupList values only change when the tensor is rebuilt or modified in
// place; both are captured by (impl ptr, data ptr, version, numel). A cache
// hit skips the per-call synchronous D2H copy that dominates grouped-call
// host time. The guard is defense-in-depth: a miss simply revalidates.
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

std::mutex gGroupListMutex;
std::unordered_map<GroupListKey, bool, GroupListKeyHash> gGroupListValidated;

bool GroupListAlreadyValidated(const at::Tensor& tensor) {
    const auto* impl = tensor.unsafeGetTensorImpl();
    GroupListKey key{impl, tensor.const_data_ptr(), impl->version_counter().current_version(), tensor.numel()};
    std::lock_guard<std::mutex> guard(gGroupListMutex);
    return gGroupListValidated.find(key) != gGroupListValidated.end();
}

void MarkGroupListValidated(const at::Tensor& tensor) {
    const auto* impl = tensor.unsafeGetTensorImpl();
    GroupListKey key{impl, tensor.const_data_ptr(), impl->version_counter().current_version(), tensor.numel()};
    std::lock_guard<std::mutex> guard(gGroupListMutex);
    if (gGroupListValidated.size() > 4096) {
        gGroupListValidated.clear();
    }
    gGroupListValidated.emplace(key, true);
}
} // namespace

std::tuple<at::Tensor, c10::optional<at::Tensor>, at::Tensor> QuantMax(
    const at::Tensor& x, const c10::optional<at::Tensor>& scale,
    const c10::optional<at::Tensor>& groupList, c10::string_view roundMode,
    int64_t dstType, double dstTypeMax)
{
    TORCH_CHECK(x.defined() && x.device().type() == at::kPrivateUse1, "x must be on NPU");
    TORCH_CHECK(x.dim() >= 2 && x.dim() <= 8, "x rank must be 2..8");
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                x.scalar_type() == at::kBFloat16, "unsupported x dtype");
    const bool hasScale = scale.has_value() && scale->defined();
    const bool hasGroup = groupList.has_value() && groupList->defined();
    const int64_t groups = hasGroup ? groupList->numel() : 1;
    TORCH_CHECK(groups >= 1 && groups <= MAX_GROUP_NUM, "group count must be 1..384");
    if (hasScale) {
        TORCH_CHECK(scale->device() == x.device() && scale->scalar_type() == at::kFloat &&
                    scale->dim() == 1 && scale->numel() == groups,
                    "scale must be float32 [num_groups] on the same NPU; values multiply x");
    }
    if (hasGroup) {
        TORCH_CHECK(groupList->device() == x.device() && groupList->scalar_type() == at::kLong &&
                    groupList->dim() == 1, "groupList must be int64 [num_groups] on the same NPU");
        if (!GroupListAlreadyValidated(*groupList)) {
            // groupList holds cumulative end rows on dim-0: each value in
            // [0, x.size(0)], non-decreasing (equal neighbors mean an empty
            // group), and the last value must cover all rows.
            at::Tensor groupHost = groupList->cpu();
            const int64_t* ends = groupHost.data_ptr<int64_t>();
            const int64_t rows = x.size(0);
            for (int64_t i = 0; i < groups; ++i) {
                TORCH_CHECK(ends[i] >= 0 && ends[i] <= rows,
                            "groupList[", i, "]=", ends[i], " is out of range [0, ", rows, "]");
                TORCH_CHECK(i == 0 || ends[i] >= ends[i - 1],
                            "groupList must be non-decreasing (cumulative end rows): groupList[", i,
                            "]=", ends[i], " < groupList[", i - 1, "]=", ends[i - 1]);
            }
            TORCH_CHECK(ends[groups - 1] == rows,
                        "the last element of groupList must equal x.shape[0]: got ", ends[groups - 1],
                        ", expected ", rows);
            MarkGroupListValidated(*groupList);
        }
    }
    TORCH_CHECK(dstType == 34 || dstType == 35 || dstType == 36, "unsupported dstType");
    TORCH_CHECK((dstType == 34 && (roundMode == "round" || roundMode == "hybrid")) ||
                (dstType != 34 && roundMode == "rint"), "roundMode does not match dstType");
    TORCH_CHECK(dstTypeMax >= 0.0 && dstTypeMax <= DST_TYPE_MAX_LIMIT, "invalid dstTypeMax");

    const at::ScalarType yDtype = dstType == 34 ? at::kByte :
                                   dstType == 35 ? at::ScalarType::Float8_e5m2 :
                                                    at::ScalarType::Float8_e4m3fn;
    const aclDataType aclYDtype = dstType == 34 ? ACL_HIFLOAT8 :
                                    dstType == 35 ? ACL_FLOAT8_E5M2 : ACL_FLOAT8_E4M3FN;
    at::Tensor y = at::empty(x.sizes(), x.options().dtype(yDtype));
    // amax is a mandatory output with shape [num_groups].
    at::Tensor amax = at::empty({groups}, x.options());
    c10::optional<at::Tensor> yScale = hasScale ? c10::nullopt :
        c10::optional<at::Tensor>(at::empty({groups}, x.options().dtype(at::kFloat)));
    TensorWrapper yWrapper = {y, aclYDtype};
    char* roundModePtr = const_cast<char*>(roundMode.data());
    float dstTypeMaxF32 = static_cast<float>(dstTypeMax);
    ACLNN_CMD(aclnnGroupedQuantMaxV2, x, scale, groupList,
              roundModePtr, dstType, dstTypeMaxF32, yWrapper, amax, yScale);
    return std::make_tuple(std::move(y), std::move(yScale), std::move(amax));
}

} // namespace quant
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("quant_max", &cann_ops_nn::quant::QuantMax,
          "GroupedQuantMaxV2 quantization operator on NPU (static/dynamic per-group quant to FP8)");
}
