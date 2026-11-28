/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>
#include <torch/extension.h>
#include "aclnn_common.h"

namespace cann_ops_nn::index {
namespace {
using WorkspaceQuery = int (*)(aclTensor*, int64_t, const aclTensor*, const aclTensor*, uint64_t*, aclOpExecutor**);
using Launch = int (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

template <typename Function>
Function load_acl_function(const char* name)
{
    auto* address = GetOpApiFuncAddr(name);
    TORCH_CHECK(address, "Missing CANN symbol ", name, "; source the custom ops-nn package environment first");
    return reinterpret_cast<Function>(address);
}

std::unique_ptr<aclTensor, AclDestroyTensor> make_nd_descriptor(const at::Tensor& tensor, aclDataType dtype)
{
    static const auto create = load_acl_function<AclCreateTensor>("aclCreateTensor");
    static const auto destroy = load_acl_function<AclDestroyTensor>("aclDestroyTensor");
    TORCH_CHECK(tensor.is_contiguous() && at_npu::native::get_npu_format(tensor) == ACL_FORMAT_ND,
                "inplace_index_add_with_sorted expects contiguous ND tensors");
    // This ACLNN entry requires ND and matching view/storage shapes. The generic
    // ACLNN conversion describes a 3D base tensor as NCL with flat storage.
    const auto shape = tensor.sizes();
    auto* descriptor = create(shape.data(), shape.size(), dtype, tensor.strides().data(), 0,
                              ACL_FORMAT_ND, shape.data(), shape.size(), tensor.data_ptr());
    TORCH_CHECK(descriptor != nullptr, "aclCreateTensor failed for inplace_index_add_with_sorted");
    return {descriptor, destroy};
}
}  // namespace

at::Tensor inplace_index_add_with_sorted(
    at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& source)
{
    TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1 &&
                    self.device() == source.device() && self.device() == index.device(),
                "self, source and index must be on the same NPU device");
    TORCH_CHECK(self.scalar_type() == at::kFloat && source.scalar_type() == at::kFloat,
                "self and source must have dtype torch.float32");
    TORCH_CHECK(index.scalar_type() == at::kInt || index.scalar_type() == at::kLong,
                "index must have dtype torch.int32 or torch.int64");
    const c10::DeviceGuard guard(self.device());
    const auto index_dtype = index.scalar_type() == at::kLong ? ACL_INT64 : ACL_INT32;
    const auto destination = make_nd_descriptor(self, ACL_FLOAT);
    const auto indices = make_nd_descriptor(index, index_dtype);
    const auto updates = make_nd_descriptor(source, ACL_FLOAT);
    static const auto query = load_acl_function<WorkspaceQuery>("aclnnInplaceIndexAddWithSortedGetWorkspaceSize");
    static const auto launch = load_acl_function<Launch>("aclnnInplaceIndexAddWithSorted");

    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    auto status = query(destination.get(), dim, indices.get(), updates.get(), &workspace_size, &executor);
    TORCH_CHECK(status == 0, "aclnnInplaceIndexAddWithSortedGetWorkspaceSize failed: ", status);
    at::Tensor workspace;
    if (workspace_size != 0) {
        workspace = at::empty({static_cast<int64_t>(workspace_size)}, self.options().dtype(at::kByte));
    }
    const auto stream = c10_npu::getCurrentNPUStream(self.device().index()).stream();
    status = launch(workspace_size ? workspace.data_ptr() : nullptr, workspace_size, executor, stream);
    TORCH_CHECK(status == 0, "aclnnInplaceIndexAddWithSorted failed: ", status);
    return self;
}
}  // namespace cann_ops_nn::index

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("inplace_index_add_with_sorted", &cann_ops_nn::index::inplace_index_add_with_sorted,
          "InplaceIndexAddWithSorted on NPU");
}
