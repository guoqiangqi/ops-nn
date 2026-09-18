// Real public-API test adapter. No padding, widening, bias fusion, layer loop,
// empty-result bypass, or replacement kernel is implemented in this file.
#include "lstm_aclnn.h"
#include <c10/core/GradMode.h>
#include "aclnn_lstm.h"
#include "aclnn_lstm_backward.h"
#include <torch/autograd.h>
#include "aclnn/acl_meta.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/aten/CustomFunctions.h"
#include <array>
#include <algorithm>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <vector>

namespace npu_vf_testkits {
namespace {
struct TensorDeleter { void operator()(aclTensor* p) const { if (p) aclDestroyTensor(p); } };
struct ListDeleter { void operator()(aclTensorList* p) const { if (p) aclDestroyTensorList(p); } };
struct BoolDeleter { void operator()(aclBoolArray* p) const { if (p) aclDestroyBoolArray(p); } };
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
    explicit CallState(c10::Device expected, bool backward = false) : device(expected), rank3Ncl(backward) {}
    c10::Device device;
    bool rank3Ncl;
    std::vector<at::Tensor> tensors;
    std::vector<TensorHandle> descriptions;
    std::vector<ListHandle> lists;
    std::unique_ptr<aclBoolArray, BoolDeleter> outputMask;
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
        // Same base-storage descriptor convention as upstream op-plugin ConvertType:
        // rank-3 backward tensors are labelled NCL, with unchanged bytes/strides.
        const auto descriptorFormat = rank3Ncl && tensor.dim() == 3 ? ACL_FORMAT_NCL : ACL_FORMAT_ND;
        auto* desc = aclCreateTensor(tensor.sizes().data(), tensor.dim(), dtype, tensor.strides().data(),
            tensor.storage_offset(), descriptorFormat, &storageElements, 1,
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
using SavedPlanes = std::array<std::vector<at::Tensor>, 7>;
std::tuple<at::Tensor, at::Tensor, at::Tensor> Forward(
    const at::Tensor& input, at::TensorList hx, at::TensorList params, bool hasBias,
    int64_t layers, double dropout, bool train, bool bidirectional, bool batchFirst,
    SavedPlanes* retained)
{
    const c10::OptionalDeviceGuard guard(input.device());
    TORCH_CHECK(input.dim() == 3 && hx.size() == 2 && hx[0].dim() == 3,
                "ACLNN ST output allocation needs input rank 3 and hx=[h0,c0], h0 rank 3");
    TORCH_CHECK(layers > 0, "ACLNN ST requires positive num_layers");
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
        for (size_t slot = 0; slot < saved.size(); ++slot) {
            std::vector<at::Tensor> planes;
            for (int64_t i = 0; i < layers * directions; ++i)
                // Request the public FP32 cache contract directly from ACLNN.
                planes.push_back(at::empty({t, b, h}, input.options().dtype(at::kFloat)));
            saved[slot] = state->DescribeList(planes);
            if (retained) (*retained)[slot] = planes;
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

struct BackwardApi {
    void* handle;
    decltype(&aclnnLstmBackwardGetWorkspaceSize) prepare;
    decltype(&aclnnLstmBackward) run;
    BackwardApi()
    {
        const char* requested = std::getenv("NPU_VF_ACLNN_BACKWARD_LIBRARY");
        TORCH_CHECK(requested && requested[0] == '/',
                    "ACLNN backward requires explicit NPU_VF_ACLNN_BACKWARD_LIBRARY; no raw fallback");
        const auto path = std::filesystem::canonical(requested).string();
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        TORCH_CHECK(handle, "Cannot load candidate backward library: ", dlerror());
        prepare = reinterpret_cast<decltype(prepare)>(dlsym(handle, "aclnnLstmBackwardGetWorkspaceSize"));
        run = reinterpret_cast<decltype(run)>(dlsym(handle, "aclnnLstmBackward"));
        for (void* fn : {reinterpret_cast<void*>(prepare), reinterpret_cast<void*>(run)}) {
            Dl_info info{};
            TORCH_CHECK(fn && dladdr(fn, &info) && info.dli_fname &&
                        std::filesystem::canonical(info.dli_fname).string() == path,
                        "Backward symbol did not resolve to explicitly selected candidate library");
        }
    }
};

class AclnnAutograd : public torch::autograd::Function<AclnnAutograd> {
public:
    static torch::autograd::variable_list forward(torch::autograd::AutogradContext* ctx,
        const at::Tensor& input, at::TensorList hxParams, bool hasBias, int64_t layers,
        double dropout, bool bidirectional, bool batchFirst)
    {
        TORCH_CHECK(hxParams.size() >= 2, "ACLNN autograd requires hx=[h0,c0]");
        SavedPlanes planes;
        auto out = Forward(input, hxParams.slice(0, 2), hxParams.slice(2), hasBias,
                           layers, dropout, true, bidirectional, batchFirst, &planes);
        torch::autograd::variable_list saved{input};
        saved.insert(saved.end(), hxParams.begin(), hxParams.end());
        saved.insert(saved.end(), {std::get<0>(out), std::get<1>(out), std::get<2>(out)});
        for (const auto& slot : planes) saved.insert(saved.end(), slot.begin(), slot.end());
        ctx->save_for_backward(saved);
        ctx->saved_data["param_count"] = static_cast<int64_t>(hxParams.size() - 2);
        ctx->saved_data["has_bias"] = hasBias;
        ctx->saved_data["layers"] = layers;
        ctx->saved_data["dropout"] = dropout;
        ctx->saved_data["bidirectional"] = bidirectional;
        ctx->saved_data["batch_first"] = batchFirst;
        ctx->set_materialize_grads(false);
        return {std::get<0>(out), std::get<1>(out), std::get<2>(out)};
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list gradOutputs)
    {
        TORCH_CHECK(!at::GradMode::is_enabled(), "ACLNN testkit does not implement double backward");
        at::AutoDispatchBelowADInplaceOrView dispatchGuard;
        const auto saved = ctx->get_saved_variables();
        const auto& x = saved[0];
        const c10::OptionalDeviceGuard deviceGuard(x.device());
        const int64_t count = ctx->saved_data["param_count"].toInt();
        const int64_t layers = ctx->saved_data["layers"].toInt();
        const bool bidirectional = ctx->saved_data["bidirectional"].toBool();
        const int64_t planeCount = layers * (bidirectional ? 2 : 1);
        TORCH_CHECK(saved.size() == static_cast<size_t>(6 + count + 7 * planeCount),
                    "ACLNN saved-state count mismatch");
        static BackwardApi api;
        auto state = std::make_shared<CallState>(x.device(), true);
        const at::TensorList all(saved);
        auto* xDesc = state->Describe(x);
        auto* hx = state->DescribeList(all.slice(1, 2));
        auto* params = state->DescribeList(all.slice(3, count));
        std::array<aclTensor*, 3> upstream{};
        for (size_t k = 0; k < upstream.size(); ++k) {
            // Missing upstream gradients mean zero, not undefined memory. These
            // are caller seeds, not fabricated forward saved states.
            auto value = gradOutputs[k].defined() ? gradOutputs[k] : at::zeros_like(saved[3 + count + k]);
            upstream[k] = state->Describe(value);
        }
        std::array<aclTensorList*, 7> planes{};
        for (size_t k = 0; k < planes.size(); ++k)
            planes[k] = state->DescribeList(all.slice(6 + count + k * planeCount, planeCount));
        auto dx = at::empty_like(x), dh = at::empty_like(saved[1]), dc = at::empty_like(saved[2]);
        std::vector<at::Tensor> dparams;
        for (int64_t k = 0; k < count; ++k) dparams.push_back(at::empty_like(saved[3 + k]));
        auto* dxDesc = state->Describe(dx);
        auto* dhDesc = state->Describe(dh);
        auto* dcDesc = state->Describe(dc);
        auto* dpDesc = state->DescribeList(dparams);
        const bool mask[] = {true, true, true, true};
        state->outputMask.reset(aclCreateBoolArray(mask, 4));
        TORCH_CHECK(state->outputMask, "aclCreateBoolArray failed");
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        const auto status = api.prepare(xDesc, hx, params, upstream[0], upstream[1], upstream[2],
            planes[0], planes[1], planes[2], planes[3], planes[4], planes[5], planes[6], nullptr,
            ctx->saved_data["has_bias"].toBool(), layers, ctx->saved_data["dropout"].toDouble(),
            true, bidirectional, ctx->saved_data["batch_first"].toBool(), state->outputMask.get(),
            dxDesc, dhDesc, dcDesc, dpDesc, &bytes, &executor);
        TORCH_CHECK(status == 0, "candidate aclnnLstmBackwardGetWorkspaceSize failed, status=", status,
                    "; no dtype adaptation or raw fallback");
        TORCH_CHECK(executor && bytes <= static_cast<uint64_t>(INT64_MAX), "Invalid backward executor/workspace");
        auto workspace = at::empty({static_cast<int64_t>(bytes)}, x.options().dtype(at::kByte));
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        auto run = api.run;
        auto call = [state, workspace, executor, bytes, stream, run]() -> int {
            const auto status = run(bytes ? workspace.data_ptr() : nullptr, bytes, executor, stream);
            TORCH_CHECK(status == 0, "candidate aclnnLstmBackward failed, status=", status, "; no retry/fallback");
            return 0;
        };
        at_npu::native::OpCommand::RunOpApi("CandidateAclnnLstmBackward", call);
        torch::autograd::variable_list grads{dx, dh, dc};
        grads.insert(grads.end(), dparams.begin(), dparams.end());
        // Non-Tensor forward arguments still occupy five return slots.
        for (int k = 0; k < 5; ++k) grads.emplace_back();
        return grads;
    }
};
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> LstmAclnn(
    const at::Tensor& input, at::TensorList hx, at::TensorList params, bool hasBias,
    int64_t layers, double dropout, bool train, bool bidirectional, bool batchFirst)
{
    return Forward(input, hx, params, hasBias, layers, dropout, train, bidirectional, batchFirst, nullptr);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> LstmAclnnAutograd(
    const at::Tensor& input, at::TensorList hx, at::TensorList params, bool hasBias,
    int64_t layers, double dropout, bool train, bool bidirectional, bool batchFirst)
{
    const auto requiresGrad = [](const at::Tensor& t) { return t.requires_grad(); };
    const bool reachable = at::GradMode::is_enabled() && (input.requires_grad() ||
        std::any_of(hx.begin(), hx.end(), requiresGrad) || std::any_of(params.begin(), params.end(), requiresGrad));
    if (!reachable) return LstmAclnn(input, hx, params, hasBias, layers, dropout, train, bidirectional, batchFirst);
    TORCH_CHECK(train, "ACLNN backward requires train=True and real forward saved states");
    std::vector<at::Tensor> hxParams(hx.begin(), hx.end());
    hxParams.insert(hxParams.end(), params.begin(), params.end());
    auto out = AclnnAutograd::apply(input, at::TensorList(hxParams), hasBias, layers, dropout, bidirectional, batchFirst);
    return {out[0], out[1], out[2]};
}
}
