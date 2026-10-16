// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Test adapter only: call the installed CANN GMM with the same raw MX buffers
// used by the fusion. No format conversion, dequantization or CPU math here.
#include "aclnn_common.h"
#include "gmm_mx_descriptors.h"
#include <iostream>
#include <string>

namespace gmsq_reference {
struct GmmApi {
    void* workspace = nullptr;
    void* launch = nullptr;
    std::string provider;

    GmmApi()
    {
        // Deliberately do NOT search libcust_opapi: the reference must be the
        // CANN builtin, not another custom GMM installation. Keep handles open.
        for (const char* name : {"libopapi_transformer.so", "libopapi.so", "libopapi_nn.so"}) {
            void* handle = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (handle == nullptr) {
                continue;
            }
            auto ws = dlsym(handle, "aclnnGroupedMatmulWeightNzGetWorkspaceSize");
            auto run = dlsym(handle, "aclnnGroupedMatmulWeightNz");
            if (ws != nullptr && run != nullptr) {
                workspace = ws;
                launch = run;
                Dl_info info{};
                provider = dladdr(ws, &info) && info.dli_fname ? info.dli_fname : name;
                std::cout << "[CANN-GMM-PROVIDER] " << provider << std::endl;
                return;
            }
            dlclose(handle);
        }
        TORCH_CHECK(false, "CANN builtin aclnnGroupedMatmulWeightNz was not found. ",
                    "Source the CANN 9.2 environment; a custom GMM is not used as fallback.");
    }
};

// ACLNN_CMD resolves unqualified names at its expansion site. Override ONLY
// the two GMM entries; descriptor/runtime helpers keep the repository resolver.
void* GetOpApiFuncAddr(const char* name)
{
    if (std::strcmp(name, "aclnnGroupedMatmulWeightNzGetWorkspaceSize") == 0 ||
        std::strcmp(name, "aclnnGroupedMatmulWeightNz") == 0) {
        static GmmApi api;
        return std::strcmp(name, "aclnnGroupedMatmulWeightNz") == 0 ? api.launch : api.workspace;
    }
    return ::GetOpApiFuncAddr(name);
}

std::vector<int64_t> Strides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> result(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        result[i] = result[i + 1] * shape[i + 1];
    }
    return result;
}

aclTensor* Descriptor(const at::Tensor& carrier, aclDataType dtype, aclFormat format,
                      const std::vector<int64_t>& view, const std::vector<int64_t>& storage,
                      const std::vector<int64_t>& viewStrides = {})
{
    static const auto create = GET_OP_API_FUNC(CreateTensor);
    TORCH_CHECK(create != nullptr, "aclCreateTensor is unavailable");
    TORCH_CHECK(carrier.is_contiguous(), "reference carriers must be contiguous");
    const auto strides = viewStrides.empty() ? Strides(view) : viewStrides;
    auto result = create(view.data(), view.size(), dtype, strides.data(), 0, format,
                         storage.data(), storage.size(), const_cast<void*>(carrier.data_ptr()));
    TORCH_CHECK(result != nullptr, "aclCreateTensor failed: ", aclGetRecentErrMsg());
    return result;
}

aclTensorList* List(aclTensor* tensor)
{
    static const auto create = GET_OP_API_FUNC(CreateTensorList);
    TORCH_CHECK(create != nullptr, "aclCreateTensorList is unavailable");
    const aclTensor* values[] = {tensor};
    auto result = create(values, 1);
    TORCH_CHECK(result != nullptr, "aclCreateTensorList failed: ", aclGetRecentErrMsg());
    return result;
}

at::Tensor gmm(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& scaleB,
               const at::Tensor& scaleA, const at::Tensor& groups, const std::vector<int64_t>& dims)
{
    TORCH_CHECK(dims.size() == 3, "weight_dims must be [E,K,N]");
    const auto e = dims[0], k = dims[1], n = dims[2], m = x.size(0);
    TORCH_CHECK(e > 0 && k > 0 && n > 0 && k % 64 == 0 && n % 64 == 0,
                "invalid MX weight dimensions");
    TORCH_CHECK(x.scalar_type() == at::kByte && weight.scalar_type() == at::kByte &&
                    scaleB.scalar_type() == at::kByte && scaleA.scalar_type() == at::kByte,
                "reference uses uint8 raw E4M3/E2M1/E8M0 carriers");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == k && weight.numel() == e * k * n / 2 &&
                    scaleA.sizes().vec() == std::vector<int64_t>({m, k / 64, 2}) &&
                    scaleB.sizes().vec() == std::vector<int64_t>({e, n, k / 64, 2}) &&
                    groups.dim() == 1 && groups.numel() == e && groups.scalar_type() == at::kLong,
                "invalid reference tensor shapes/dtypes");
    for (const auto& tensor : {x, weight, scaleB, scaleA, groups}) {
        TORCH_CHECK(torch_npu::utils::is_npu(tensor) && tensor.device() == x.device(),
                    "all reference inputs must be on the same NPU");
    }
    auto output = at::empty({m, n}, x.options().dtype(at::kBFloat16));
    const auto desc = MakeMxDescriptors(e, k, n);
    auto xList = List(Descriptor(x, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND, {m, k}, {m, k}));
    auto wList = List(Descriptor(weight, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ,
                                 desc.weightView, desc.weightStorage, desc.weightStrides));
    auto bList = List(Descriptor(scaleB, ACL_FLOAT8_E8M0, ACL_FORMAT_NCHW,
                                 desc.scaleBView, desc.scaleBStorage, desc.scaleBStrides));
    auto aList = List(Descriptor(scaleA, ACL_FLOAT8_E8M0, ACL_FORMAT_NCL,
                                 {m, k / 64, 2}, {m, k / 64, 2}));
    auto outList = List(Descriptor(output, ACL_BF16, ACL_FORMAT_ND, {m, n}, {m, n}));
    aclTensorList* absent = nullptr;
    aclIntArray* tuning = nullptr;
    TensorWrapper groupWrapper = {groups, ACL_INT64};
    int64_t splitItem = 3, groupType = 0, groupListType = 1, actType = 0, quantGroupSize = 0;
    // Argument order audited against the CANN WeightNz public signature.
    // Float8_E8M0 scaleB belongs to antiquantScale, scaleA to perTokenScale.
    ACLNN_CMD(aclnnGroupedMatmulWeightNz, xList, wList, absent, absent, absent, bList,
              absent, aList, groupWrapper, absent, absent, absent, splitItem, groupType,
              groupListType, actType, tuning, quantGroupSize, outList, absent, absent);
    return output;
}
} // namespace gmsq_reference

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("gmm", &gmsq_reference::gmm, "CANN builtin MX GMM reference with raw NZ buffers");
}
