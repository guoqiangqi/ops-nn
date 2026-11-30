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
#include <array>
#include <ATen/MemoryOverlap.h>
#include <torch/extension.h>
#include "aclnn_common.h"

namespace cann_ops_nn::index {
namespace {
using WorkspaceQuery = int (*)(aclTensor*, const aclTensor*, const aclTensor*, uint64_t*, aclOpExecutor**);
using Launch = int (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

template <typename Function>
Function load_acl_function(const char* name)
{
    auto* address = GetOpApiFuncAddr(name);
    TORCH_CHECK(address, "Missing CANN symbol ", name, "; source the custom ops-nn package environment first");
    return reinterpret_cast<Function>(address);
}

std::unique_ptr<aclTensor, AclDestroyTensor> make_nd_descriptor(const at::Tensor& tensor, aclDataType dtype,
                                                                at::IntArrayRef shape, at::IntArrayRef strides)
{
    static const auto create = load_acl_function<AclCreateTensor>("aclCreateTensor");
    static const auto destroy = load_acl_function<AclDestroyTensor>("aclDestroyTensor");
    const auto format = at_npu::native::get_npu_format(tensor);
    // Torch NPU uses NCHW and NCDHW for ordinary contiguous 4D and 5D tensors.
    const bool dense = format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW || format == ACL_FORMAT_NCDHW;
    TORCH_CHECK(tensor.is_contiguous() && dense, "sorted_segment_sum_ expects dense row-major tensors");
    // Describe the flattened dimensions directly. The kernel sees the same
    // contiguous memory as the original tensor, with the segment axis in the middle.
    auto* descriptor = create(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                              shape.size(), tensor.data_ptr());
    TORCH_CHECK(descriptor != nullptr, "aclCreateTensor failed for inplace_sorted_segment_sum");
    return {descriptor, destroy};
}
} // namespace

void inplace_sorted_segment_sum(at::Tensor& self, const at::Tensor& source, const at::Tensor& segment_ids, int64_t axis)
{
    TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1 && self.device() == source.device() &&
                    self.device() == segment_ids.device(),
                "self, source and segment_ids must be on the same NPU device");
    const auto dtype = self.scalar_type();
    TORCH_CHECK(dtype == source.scalar_type() && (dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16),
                "self and source must have matching float32, float16 or bfloat16 dtypes");
    TORCH_CHECK(segment_ids.scalar_type() == at::kInt || segment_ids.scalar_type() == at::kLong,
                "segment_ids must have dtype torch.int32 or torch.int64");
    TORCH_CHECK(axis >= 0 && axis < source.dim() && self.dim() == source.dim(), "invalid segment axis or output rank");
    TORCH_CHECK(source.size(axis) > 0 && source.numel() > 0 && self.size(axis) > 0,
                "the kernel requires a nonempty source and segment axis");
    const c10::DeviceGuard guard(self.device());
    at::assert_no_overlap(self, source);
    at::assert_no_overlap(self, segment_ids);
    TORCH_CHECK((source.is_non_overlapping_and_dense() || !self.is_alias_of(source)) &&
                    (segment_ids.is_non_overlapping_and_dense() || !self.is_alias_of(segment_ids)),
                "sorted_segment_sum_ cannot update a destination that overlaps a strided input");
    const auto contiguous_source = source.contiguous();
    const auto contiguous_ids = segment_ids.contiguous();

    int64_t width = 1;
    for (int64_t i = axis + 1; i < source.dim(); ++i) {
        width *= source.size(i);
    }
    const auto rows = source.size(axis);
    const auto groups = self.size(axis);
    const auto outer = source.numel() / rows / width;
    const std::array<int64_t, 3> source_shape{outer, rows, width};
    const std::array<int64_t, 3> source_strides{rows * width, width, 1};
    const std::array<int64_t, 3> result_shape{outer, groups, width};
    const std::array<int64_t, 3> result_strides{groups * width, width, 1};

    const auto index_dtype = segment_ids.scalar_type() == at::kLong ? ACL_INT64 : ACL_INT32;
    const auto data_dtype = ConvertToAclDataType(dtype);
    const auto destination = make_nd_descriptor(self, data_dtype, result_shape, result_strides);
    const auto indices = make_nd_descriptor(contiguous_ids, index_dtype, contiguous_ids.sizes(),
                                            contiguous_ids.strides());
    const auto updates = make_nd_descriptor(contiguous_source, data_dtype, source_shape, source_strides);
    static const auto query = load_acl_function<WorkspaceQuery>("aclnnInplaceSortedSegmentSumGetWorkspaceSize");
    static const auto launch = load_acl_function<Launch>("aclnnInplaceSortedSegmentSum");

    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    auto status = query(destination.get(), updates.get(), indices.get(), &workspace_size, &executor);
    TORCH_CHECK(status == 0, "aclnnInplaceSortedSegmentSumGetWorkspaceSize failed: ", status);
    at::Tensor workspace;
    if (workspace_size != 0) {
        workspace = at::empty({static_cast<int64_t>(workspace_size)}, self.options().dtype(at::kByte));
    }
    const auto stream = c10_npu::getCurrentNPUStream(self.device().index()).stream();
    status = launch(workspace_size ? workspace.data_ptr() : nullptr, workspace_size, executor, stream);
    TORCH_CHECK(status == 0, "aclnnInplaceSortedSegmentSum failed: ", status);
}
} // namespace cann_ops_nn::index

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("inplace_sorted_segment_sum", &cann_ops_nn::index::inplace_sorted_segment_sum,
          "InplaceSortedSegmentSum on NPU");
}
