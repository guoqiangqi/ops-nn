// Real public-API test adapter. No padding, widening, bias fusion, layer loop,
// empty-result bypass, or replacement kernel is implemented in this file.
#include "lstm_aclnn.h"
#include <c10/core/GradMode.h>
#include "aclnn_lstm.h"
#include "aclnn/acl_meta.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/aten/CustomFunctions.h"
#include <array>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <vector>

namespace npu_vf_testkits {
namespace {
struct TensorDeleter { void operator()(aclTensor* p) const { if (p) aclDestroyTensor(p); } };
struct ListDeleter { void operator()(aclTensorList* p) const { if (p) aclDestroyTensorList(p); } };
using TensorHandle = std::unique_ptr<aclTensor, TensorDeleter>;
using ListHandle = std::unique_ptr<aclTensorList, ListDeleter>;

struct PublicApi {
    void* handle;
    decltype(&aclnnLSTMGetWorkspaceSize) prepare;
    decltype(&aclnnLSTM) run;
    std::string path;
    PublicApi()
    {
        const char* requested = std::getenv("NPU_VF_ACLNN_LIBRARY");
        const char* opp = std::getenv("ASCEND_CUSTOM_OPP_PATH");
        TORCH_CHECK(requested && requested[0] == '/' && opp && *opp,
                    "aclnn ST requires explicit NPU_VF_ACLNN_LIBRARY and ASCEND_CUSTOM_OPP_PATH");
        path = std::filesystem::canonical(requested).string();
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        TORCH_CHECK(handle, "Cannot load candidate ACLNN library: ", dlerror());
        prepare = reinterpret_cast<decltype(prepare)>(dlsym(handle, "aclnnLSTMGetWorkspaceSize"));
        run = reinterpret_cast<decltype(run)>(dlsym(handle, "aclnnLSTM"));
        for (void* fn : {reinterpret_cast<void*>(prepare), reinterpret_cast<void*>(run)}) {
            Dl_info info{};
            TORCH_CHECK(fn && dladdr(fn, &info) && info.dli_fname &&
                            std::filesystem::canonical(info.dli_fname).string() == path,
                        "ACLNN symbol did not resolve to explicitly selected candidate library");
        }
        // Keep the library loaded for the process lifetime: queued work and
        // framework registrations may outlive an individual Python call.
    }
};

struct CallState {
    explicit CallState(c10::Device expected) : device(expected) {}
    c10::Device device;
    std::vector<at::Tensor> tensors;
    std::vector<TensorHandle> descriptions;
    std::vector<ListHandle> lists;
    aclTensor* Describe(const at::Tensor& tensor)
    {
        TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                    "ACLNN test inputs must already be NPU tensors");
        TORCH_CHECK(tensor.device() == device, "ACLNN ST refuses mixed NPU devices");
        const auto format = at_npu::native::custom_ops::get_npu_format(tensor);
        TORCH_CHECK(format == ACL_FORMAT_ND,
                    "ACLNN ST currently requires ND storage; got ", format,
                    "; no implicit format conversion");
        aclDataType dtype;
        switch (tensor.scalar_type()) {
            case at::kFloat: dtype = ACL_FLOAT; break;
            case at::kHalf: dtype = ACL_FLOAT16; break;
            case at::kBFloat16: dtype = ACL_BF16; break;
            default: TORCH_CHECK(false, "ACLNN ST unsupported tensor dtype: ", tensor.scalar_type());
        }
        const int64_t storageElements = tensor.storage().nbytes() / tensor.element_size();
        // Preserve strides/storage offset, including non-contiguous views.
        auto* desc = aclCreateTensor(tensor.sizes().data(), tensor.dim(), dtype, tensor.strides().data(),
            tensor.storage_offset(), ACL_FORMAT_ND, &storageElements, 1,
            const_cast<void*>(tensor.storage().data()));
        TORCH_CHECK(desc, "aclCreateTensor failed");
        tensors.push_back(tensor);
        descriptions.emplace_back(desc);
        return desc;
    }
    aclTensorList* DescribeList(at::TensorList values)
    {
        const auto first = descriptions.size();
        std::vector<const aclTensor*> descs;
        for (const auto& value : values) descs.push_back(Describe(value));
        auto* list = aclCreateTensorList(descs.data(), descs.size());
        TORCH_CHECK(list, "aclCreateTensorList failed");
        // aclDestroyTensorList destroys its member aclTensors too. Transfer
        // ownership after successful creation; retain individual RAII on error.
        for (size_t i = first; i < descriptions.size(); ++i) descriptions[i].release();
        ListHandle owner(list);
        lists.push_back(std::move(owner));
        return list;
    }
};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> LstmAclnn(
    const at::Tensor& input, at::TensorList hx, at::TensorList params, bool hasBias,
    int64_t layers, double dropout, bool train, bool bidirectional, bool batchFirst)
{
    const c10::OptionalDeviceGuard guard(input.device());
    TORCH_CHECK(input.dim() == 3 && hx.size() == 2 && hx[0].dim() == 3,
                "ACLNN ST output allocation needs input rank 3 and hx=[h0,c0], h0 rank 3");
    TORCH_CHECK(layers > 0, "ACLNN ST requires positive num_layers");
    if (c10::GradMode::is_enabled()) {
        TORCH_CHECK(!input.requires_grad(), "aclnn ST is forward-only; no autograd fallback");
        for (const auto& t : hx) TORCH_CHECK(!t.requires_grad(), "aclnn ST is forward-only");
        for (const auto& t : params) TORCH_CHECK(!t.requires_grad(), "aclnn ST is forward-only");
    }
    static PublicApi api;
    const int64_t t = input.size(batchFirst ? 1 : 0), b = input.size(batchFirst ? 0 : 1);
    const int64_t h = hx[0].size(2), directions = bidirectional ? 2 : 1;
    auto y = batchFirst ? at::empty({b, t, directions * h}, input.options())
                        : at::empty({t, b, directions * h}, input.options());
    auto hy = at::empty({layers * directions, b, h}, input.options());
    auto cy = at::empty_like(hy);
    auto state = std::make_shared<CallState>(input.device());
    auto* xDesc = state->Describe(input);
    auto* paramsDesc = state->DescribeList(params);
    auto* hxDesc = state->DescribeList(hx);
    auto* yDesc = state->Describe(y);
    auto* hyDesc = state->Describe(hy);
    auto* cyDesc = state->Describe(cy);
    std::array<aclTensorList*, 7> saved{};
    if (train) {
        for (auto& list : saved) {
            std::vector<at::Tensor> planes;
            for (int64_t i = 0; i < layers * directions; ++i)
                planes.push_back(at::empty({t, b, h}, input.options()));
            list = state->DescribeList(planes);
        }
    }
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    const auto status = api.prepare(xDesc, paramsDesc, hxDesc, nullptr, hasBias, layers, dropout,
        train, bidirectional, batchFirst, yDesc, hyDesc, cyDesc, saved[0], saved[1], saved[2],
        saved[3], saved[4], saved[5], saved[6], &bytes, &executor);
    TORCH_CHECK(status == 0, "candidate aclnnLSTMGetWorkspaceSize failed, status=", status,
                "; input is not adapted or routed to another backend");
    TORCH_CHECK(executor, "aclnnLSTM returned a null executor");
    TORCH_CHECK(bytes <= static_cast<uint64_t>(INT64_MAX), "ACLNN workspace size overflow");
    auto workspace = at::empty({static_cast<int64_t>(bytes)}, input.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto run = api.run;
    auto call = [state, workspace, executor, bytes, stream, run]() -> int {
        const auto status = run(bytes ? workspace.data_ptr() : nullptr, bytes, executor, stream);
        // Phase two consumes a non-reusable executor. Returning an OOM status
        // to RunOpApi would permit its generic retry loop to reuse that pointer.
        TORCH_CHECK(status == 0, "candidate aclnnLSTM failed, status=", status, "; no retry/fallback");
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("CandidateAclnnLSTM", call);
    return {y, hy, cy};
}
}
