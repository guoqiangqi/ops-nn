#include "lstm_l0.h"

#include <cstdlib>
#include <memory>
#include <vector>
#include "aclnn/acl_meta.h"
#include "opdev/make_op_executor.h"
#include "single_layer_lstm.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace npu_vf_testkits {
namespace {
struct TensorDeleter {
    void operator()(aclTensor* tensor) const { if (tensor) aclDestroyTensor(tensor); }
};
using TensorHandle = std::unique_ptr<aclTensor, TensorDeleter>;

TensorHandle Describe(const at::Tensor& tensor)
{
    TORCH_CHECK(tensor.is_contiguous(), "l0op bridge requires explicit contiguous ND tensors");
    aclDataType dtype;
    switch (tensor.scalar_type()) {
        case at::kFloat: dtype = ACL_FLOAT; break;
        case at::kHalf: dtype = ACL_FLOAT16; break;
        case at::kBFloat16: dtype = ACL_BF16; break;
        default: TORCH_CHECK(false, "l0op bridge: unsupported dtype ", tensor.scalar_type());
    }
    // data_ptr already addresses the first view element: offset must be zero,
    // even for a contiguous slice with nonzero ATen storage_offset.
    auto sizes = tensor.sizes().vec();
    auto strides = tensor.strides().vec();
    TensorHandle result(aclCreateTensor(sizes.data(), sizes.size(), dtype, strides.data(), 0,
                                         ACL_FORMAT_ND, sizes.data(), sizes.size(), tensor.data_ptr()));
    TORCH_CHECK(result != nullptr, "aclCreateTensor failed in l0op bridge");
    return result;
}
}

void RunLstmL0(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b,
               const at::Tensor& h0, const at::Tensor& c0,
               const std::array<at::Tensor, 8>& outputs,
               int64_t logicalInputSize, int64_t logicalHiddenSize)
{
    const char* opp = std::getenv("ASCEND_CUSTOM_OPP_PATH");
    TORCH_CHECK(opp != nullptr && *opp != '\0',
                "l0op forward requires an explicitly selected candidate ASCEND_CUSTOM_OPP_PATH; "
                "stock OPP or raw-launch fallback is not permitted");
    auto ax = Describe(x), aw = Describe(w), ab = Describe(b);
    auto ah = Describe(h0), ac = Describe(c0);
    std::array<TensorHandle, 8> out;
    for (size_t i = 0; i < out.size(); ++i) out[i] = Describe(outputs[i]);
    const char* reason = nullptr;
    TORCH_CHECK(l0op::SingleLayerLstmSupports(ax.get(), ah.get(), "UNIDIRECTIONAL", &reason),
                "production SingleLayerLstmSupports refused input: ", reason ? reason : "no reason");
    auto executor = CREATE_EXECUTOR();
    TORCH_CHECK(executor.get() != nullptr, "CREATE_EXECUTOR failed");
    auto result = l0op::SingleLayerLstm(
        ax.get(), aw.get(), ab.get(), ah.get(), ac.get(), nullptr, "UNIDIRECTIONAL", "ifjo",
        out[0].get(), out[1].get(), out[2].get(), out[3].get(), out[4].get(), out[5].get(),
        out[6].get(), out[7].get(), executor.get(), logicalInputSize, logicalHiddenSize);
    TORCH_CHECK(std::get<0>(result) != nullptr, "production l0op::SingleLayerLstm failed");
    // Inference must not silently resize a descriptor beyond its ATen allocation.
    for (size_t i = 0; i < out.size(); ++i) {
        const auto& shape = out[i]->GetViewShape();
        TORCH_CHECK(shape.GetDimNum() == outputs[i].dim(), "l0op inferred unexpected output rank");
        for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
            TORCH_CHECK(shape.GetDim(dim) == outputs[i].size(dim), "l0op inferred unexpected output shape");
        }
    }
    const uint64_t bytes = executor->GetWorkspaceSize();
    TORCH_CHECK(bytes <= static_cast<uint64_t>(INT64_MAX), "l0op workspace size overflows ATen extent");
    auto workspace = at::empty({static_cast<int64_t>(bytes)}, x.options().dtype(at::kByte));
    aclOpExecutor* raw = nullptr;
    executor.ReleaseTo(&raw);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    // The executor owns production tiling, binary selection, workspace offsets
    // and launch. No testkit PlanLstmTiling/StructToDevice/<<<>>> is used here.
    auto call = [workspace, raw, bytes, stream]() -> int {
        const auto status = CommonOpExecutorRun(bytes ? workspace.data_ptr() : nullptr, bytes, raw, stream);
        TORCH_CHECK(status == 0, "l0op executor failed, status=", status, "; no retry/fallback");
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("SingleLayerLstmL0", call);
}
}
