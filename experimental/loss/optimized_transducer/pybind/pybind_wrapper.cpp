#include <torch/extension.h>
#include "acl/acl.h"
#include "aclnn_optimized_transducer.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"

static aclDataType toAclDtype(torch::ScalarType t) {
    switch (t) {
        case torch::kFloat32: return ACL_FLOAT;
        case torch::kFloat16: return ACL_FLOAT16;
        case torch::kInt32:   return ACL_INT32;
        default: return ACL_FLOAT;
    }
}

static aclTensor* toAclTensor(const torch::Tensor& t) {
    auto c = t.contiguous();
    std::vector<int64_t> sh(c.sizes().begin(), c.sizes().end());
    std::vector<int64_t> st(c.strides().begin(), c.strides().end());
    return aclCreateTensor(sh.data(), sh.size(), toAclDtype(c.scalar_type()), st.data(), 0, 
                           ACL_FORMAT_ND, sh.data(), sh.size(), c.data_ptr());
}

static torch::Tensor npuEmpty(const std::vector<int64_t>& shape, torch::ScalarType dtype) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    size_t bytes = std::max<size_t>(n * torch::elementSize(dtype), 1);
    auto* alloc = c10_npu::NPUCachingAllocator::get();
    auto storage = c10::make_intrusive<c10::StorageImpl>(
        c10::StorageImpl::use_byte_size_t(), bytes, alloc->allocate(bytes), alloc, true);
    auto impl = c10::make_intrusive<c10::TensorImpl>(
        std::move(storage), c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
        caffe2::TypeMeta::fromScalarType(dtype));
    impl->set_sizes_contiguous(shape);
    return torch::Tensor(std::move(impl));
}

std::tuple<torch::Tensor, torch::Tensor> rnnt_loss(
    const torch::Tensor& logits, const torch::Tensor& targets,
    const torch::Tensor& logit_lens, const torch::Tensor& target_lens, int64_t blank) {
    
    int64_t B = logit_lens.size(0);
    auto loss = npuEmpty({B}, torch::kFloat32);
    auto grad = npuEmpty(logits.sizes().vec(), torch::kFloat32);
    
    std::vector<aclTensor*> ts = {
        toAclTensor(logits), toAclTensor(targets),
        toAclTensor(logit_lens), toAclTensor(target_lens),
        toAclTensor(loss), toAclTensor(grad)
    };
    
    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    aclnnOptimizedTransducerGetWorkspaceSize(
        ts[0], ts[1], ts[2], ts[3], blank, -1.0, true, ts[4], ts[5], &wsSize, &exec);
    
    void* ws = nullptr;
    if (wsSize > 0) aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
    
    auto stream = static_cast<aclrtStream>(c10_npu::getCurrentNPUStream(0).stream());
    aclnnOptimizedTransducer(ws, wsSize, exec, stream);
    
    if (ws) aclrtFree(ws);
    for (auto* t : ts) aclDestroyTensor(t);
    
    return {loss, grad};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rnnt_loss", &rnnt_loss, "RNN-T loss on NPU",
          py::arg("logits"), py::arg("targets"), 
          py::arg("logit_lengths"), py::arg("target_lengths"), py::arg("blank") = 0);
}
