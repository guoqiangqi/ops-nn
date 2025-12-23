#include <torch/script.h>
#include <torch/torch.h>
#include <tuple>

// ACL 头文件
#include "acl/acl.h"
#include "aclnn_optimized_transducer.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

// 错误检查宏
#define ACL_CHECK(expr)                                                         \
    do {                                                                        \
        aclError __ret = (expr);                                               \
        if (__ret != ACL_SUCCESS) {                                            \
            throw std::runtime_error(                                          \
                std::string("ACL error: ") + std::to_string(__ret) +           \
                " at " + __FILE__ + ":" + std::to_string(__LINE__));           \
        }                                                                       \
    } while (0)

// 获取 ACL 数据类型
aclDataType getAclDataType(const torch::Tensor& tensor) {
    switch (tensor.scalar_type()) {
        case torch::kFloat32: return ACL_FLOAT;
        case torch::kFloat16: return ACL_FLOAT16;
        case torch::kBFloat16: return ACL_BF16;
        case torch::kInt32: return ACL_INT32;
        case torch::kInt64: return ACL_INT64;
        case torch::kInt16: return ACL_INT16;
        case torch::kInt8: return ACL_INT8;
        case torch::kUInt8: return ACL_UINT8;
        case torch::kBool: return ACL_BOOL;
        default: return ACL_FLOAT;
    }
}

// 创建 aclTensor
aclTensor* createAclTensor(const torch::Tensor& tensor) {
    auto contiguous_tensor = tensor.contiguous();
    
    std::vector<int64_t> shape(contiguous_tensor.sizes().begin(), contiguous_tensor.sizes().end());
    std::vector<int64_t> strides(contiguous_tensor.strides().begin(), contiguous_tensor.strides().end());
    
    aclTensor* acl_tensor = aclCreateTensor(
        shape.data(),
        shape.size(),
        getAclDataType(contiguous_tensor),
        strides.data(),
        0,  // offset
        ACL_FORMAT_ND,
        shape.data(),
        shape.size(),
        contiguous_tensor.data_ptr()
    );
    
    if (acl_tensor == nullptr) {
        throw std::runtime_error("Failed to create aclTensor");
    }
    
    return acl_tensor;
}

// 获取当前 NPU Stream - 适配 PyTorch 2.1
aclrtStream getCurrentNPUStream() {
    int device_index = 0;
    // PyTorch 2.1 + torch_npu 的 API
    c10_npu::NPUStream npu_stream = c10_npu::getCurrentNPUStream(device_index);
    return static_cast<aclrtStream>(npu_stream.stream());
}

// 管理 aclTensor 生命周期
class AclTensorGuard {
public:
    AclTensorGuard() = default;
    ~AclTensorGuard() {
        for (auto* tensor : tensors_) {
            if (tensor) {
                aclDestroyTensor(tensor);
            }
        }
    }
    
    void add(aclTensor* tensor) {
        tensors_.push_back(tensor);
    }
    
    AclTensorGuard(const AclTensorGuard&) = delete;
    AclTensorGuard& operator=(const AclTensorGuard&) = delete;
    
private:
    std::vector<aclTensor*> tensors_;
};

// 管理 workspace 内存
class WorkspaceGuard {
public:
    explicit WorkspaceGuard(uint64_t size) : ptr_(nullptr), size_(size) {
        if (size > 0) {
            ACL_CHECK(aclrtMalloc(&ptr_, size, ACL_MEM_MALLOC_HUGE_FIRST));
        }
    }
    
    ~WorkspaceGuard() {
        if (ptr_) {
            aclrtFree(ptr_);
        }
    }
    
    void* get() const { return ptr_; }
    uint64_t size() const { return size_; }
    
    WorkspaceGuard(const WorkspaceGuard&) = delete;
    WorkspaceGuard& operator=(const WorkspaceGuard&) = delete;
    
private:
    void* ptr_;
    uint64_t size_;
};

// NPU 实现 - 返回 (loss, grad) 元组
std::tuple<torch::Tensor, torch::Tensor> RNNTOpForwardNPU(
    const torch::Tensor& logits,      // [Σ(T*U), V] 压缩格式
    const torch::Tensor& targets,     // [B, maxU]
    const torch::Tensor& logit_lengths,   // [B]
    const torch::Tensor& target_lengths,  // [B]
    int64_t blank_id
) {
    // 输入验证 - PyTorch 2.1 使用 PrivateUse1 表示 NPU
    TORCH_CHECK(logits.device().type() == c10::DeviceType::PrivateUse1,
                "logits must be on NPU device");
    TORCH_CHECK(targets.device().type() == c10::DeviceType::PrivateUse1,
                "targets must be on NPU device");
    TORCH_CHECK(logit_lengths.device().type() == c10::DeviceType::PrivateUse1,
                "logit_lengths must be on NPU device");
    TORCH_CHECK(target_lengths.device().type() == c10::DeviceType::PrivateUse1,
                "target_lengths must be on NPU device");
    
    // 数据类型验证 - 只支持 float32
    TORCH_CHECK(logits.scalar_type() == torch::kFloat32,
                "logits must be float32 type, only float32 is supported");
    
    int64_t batchSize = logit_lengths.size(0);
    
    // 确定 clamp 值（使用默认值，实际可以通过其他方式传递）
    double clamp = -1.0;
    bool fused_log_softmax = true;
    double actual_clamp;
    if (!logits.requires_grad()) {
        actual_clamp = -2.0;
    } else if (clamp <= 0) {
        actual_clamp = -1.0;
    } else {
        actual_clamp = clamp;
    }
    
    // 确保张量连续
    auto logits_contig = logits.contiguous();
    auto targets_contig = targets.contiguous();
    auto logit_lengths_contig = logit_lengths.contiguous();
    auto target_lengths_contig = target_lengths.contiguous();
    
    // 创建输出张量 - 明确指定 layout 为 kStrided，避免 NPU 特殊布局导致 "Unknown layout" 错误
    auto options_fp32 = torch::TensorOptions()
        .dtype(torch::kFloat32)
        .device(logits.device())
        .layout(torch::kStrided);
    torch::Tensor loss = torch::empty({batchSize}, options_fp32);
    
    // 对于 grad，使用明确的 options 代替 empty_like，避免复制 NPU 张量的特殊布局属性
    auto grad_options = torch::TensorOptions()
        .dtype(logits_contig.scalar_type())
        .device(logits_contig.device())
        .layout(torch::kStrided);
    torch::Tensor grad = torch::empty(logits_contig.sizes().vec(), grad_options);
    
    // 使用 RAII 管理资源
    AclTensorGuard tensor_guard;
    
    aclTensor* logits_acl = createAclTensor(logits_contig);
    tensor_guard.add(logits_acl);
    
    aclTensor* targets_acl = createAclTensor(targets_contig);
    tensor_guard.add(targets_acl);
    
    aclTensor* logit_lengths_acl = createAclTensor(logit_lengths_contig);
    tensor_guard.add(logit_lengths_acl);
    
    aclTensor* target_lengths_acl = createAclTensor(target_lengths_contig);
    tensor_guard.add(target_lengths_acl);
    
    aclTensor* loss_acl = createAclTensor(loss);
    tensor_guard.add(loss_acl);
    
    aclTensor* grad_acl = createAclTensor(grad);
    tensor_guard.add(grad_acl);
    
    // 获取 workspace 大小
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    auto ret = aclnnOptimizedTransducerGetWorkspaceSize(
        logits_acl,
        targets_acl,
        logit_lengths_acl,
        target_lengths_acl,
        blank_id,
        actual_clamp,
        fused_log_softmax,
        loss_acl,
        grad_acl,
        &workspaceSize,
        &executor
    );
    
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(
            "aclnnOptimizedTransducerGetWorkspaceSize failed: " + std::to_string(ret)
        );
    }
    
    // 分配 workspace
    WorkspaceGuard workspace_guard(workspaceSize);
    
    // 执行算子
    aclrtStream stream = getCurrentNPUStream();
    
    ret = aclnnOptimizedTransducer(
        workspace_guard.get(),
        workspace_guard.size(),
        executor,
        stream
    );
    
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(
            "aclnnOptimizedTransducer failed: " + std::to_string(ret)
        );
    }
    
    return std::make_tuple(loss, grad);
}

// 使用 pybind11 直接导出（绕过 TORCH_LIBRARY 的版本兼容性问题）
#include <torch/extension.h>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Optimized Transducer RNN-T Loss for Ascend NPU";
    m.def("rnnt_loss", &RNNTOpForwardNPU,
          "Compute RNN-T loss and gradients on NPU\n\n"
          "Args:\n"
          "    logits: [sum(T*U), V] float32 tensor on NPU\n"
          "    targets: [B, maxU] int32 tensor on NPU\n"
          "    logit_lengths: [B] int32 tensor on NPU\n"
          "    target_lengths: [B] int32 tensor on NPU\n"
          "    blank_id: blank token id\n\n"
          "Returns:\n"
          "    tuple(loss, grad): loss [B], grad [sum(T*U), V]",
          py::arg("logits"),
          py::arg("targets"),
          py::arg("logit_lengths"),
          py::arg("target_lengths"),
          py::arg("blank_id") = 0);
}