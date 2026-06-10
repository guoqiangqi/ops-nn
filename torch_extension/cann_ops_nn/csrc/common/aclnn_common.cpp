/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_common.h"

aclTensor* ConvertType(const TensorWrapper& tensor_r)
{
    static const auto aclCreateTensor = GET_OP_API_FUNC(CreateTensor);
    if (aclCreateTensor == nullptr) {
        return nullptr;
    }

    const at::Tensor& at_tensor = tensor_r.tensor_;

    if (!at_tensor.defined()) {
        return nullptr;
    }

    aclDataType acl_data_type = tensor_r.dtype;
    std::vector<int64_t> storageDims;
    c10::SmallVector<int64_t, MAX_DIM_NUM> wrapperStride = op_infer::array_to_small_vector(at_tensor.strides());
    c10::SmallVector<int64_t, MAX_DIM_NUM> wrapperShape = op_infer::array_to_small_vector(at_tensor.sizes());

    const auto dimNum = at_tensor.sizes().size();
    aclFormat format = ACL_FORMAT_ND;
    const bool isBaseFormat = IsOpInputBaseFormat(at_tensor);
    if (!isBaseFormat) {
        format = static_cast<aclFormat>(at_npu::native::get_npu_format(at_tensor));
        if (acl_data_type != ACL_STRING) {
            TORCH_CHECK(at_tensor.itemsize() > 0, "张量元素大小必须大于0。");
            storageDims = at_npu::native::get_npu_storage_sizes(at_tensor);
        }
    } else {
        switch (dimNum) {
            case 3:
                format = ACL_FORMAT_NCL;
                break;
            case 4:
                format = ACL_FORMAT_NCHW;
                break;
            case 5:
                format = ACL_FORMAT_NCDHW;
                break;
            default:
                format = ACL_FORMAT_ND;
        }
        if (acl_data_type != ACL_STRING) {
            TORCH_CHECK(at_tensor.itemsize() > 0, "张量元素大小必须大于0。");
            storageDims.push_back(at_tensor.storage().nbytes() / at_tensor.itemsize());
        }
    }

    if (acl_data_type != ACL_STRING && Is4BitDtype(acl_data_type)) {
        CollectB4ShapeInfo(at_tensor, wrapperStride, wrapperShape);
        storageDims.back() *= FP4_IN_INT8;
        if (!isBaseFormat) {
            auto realFormat = FORMAT_FAKE_TO_REAL.find(format);
            TORCH_CHECK(realFormat != FORMAT_FAKE_TO_REAL.end(), "不支持转换格式 ", format, ".");
            format = realFormat->second;
        }
    }

    auto acl_tensor =
        aclCreateTensor(wrapperShape.data(), at_tensor.sizes().size(), acl_data_type, wrapperStride.data(),
                        at_tensor.storage_offset(), format, storageDims.data(), storageDims.size(),
                        const_cast<void*>(at_tensor.storage().data()));
    return acl_tensor;
}

aclTensorList* ConvertType(const TensorListWrapper& tensor_list_wrapper)
{
    if (tensor_list_wrapper.tensor_list_.size() == 0) {
        return nullptr;
    }
    static const auto aclCreateTensorList = GET_OP_API_FUNC(CreateTensorList);
    if (aclCreateTensorList == nullptr) {
        return nullptr;
    }

    std::vector<const aclTensor*> tensor_list(tensor_list_wrapper.tensor_list_.size());
    for (size_t i = 0; i < tensor_list.size(); i++) {
        tensor_list[i] = ConvertType(TensorWrapper{
            tensor_list_wrapper.tensor_list_[i], tensor_list_wrapper.dtype});
    }
    auto acl_tensor_list = aclCreateTensorList(tensor_list.data(), tensor_list.size());
    return acl_tensor_list;
}

namespace cann_ops_nn {
namespace common {

thread_local char g_hashBuf[kHashBufSize];
thread_local int g_hashOffset = 0;

aclTensor* ConvertToAclTensor(const at::Tensor& tensor) { return ConvertType(tensor); }

at::Tensor CreateOutputTensor(const std::vector<int64_t>& shape, at::ScalarType dtype, at::Device device)
{
    return at::empty(shape, at::TensorOptions().dtype(dtype).device(device));
}

void AddParamToBuf(const at::Tensor& at_tensor)
{
    auto acl_tensor = ConvertType(at_tensor);
    MEMCPY_TO_BUF(&acl_tensor, sizeof(aclTensor*));
}

void AddParamToBuf(const at::Scalar& at_scalar)
{
    auto acl_scalar = ConvertType(at_scalar);
    MEMCPY_TO_BUF(&acl_scalar, sizeof(aclScalar*));
}

void AddParamToBuf(const at::IntArrayRef& at_array)
{
    auto acl_array = ConvertType(at_array);
    MEMCPY_TO_BUF(&acl_array, sizeof(aclIntArray*));
}

void AddParamToBuf(const at::ArrayRef<bool>& value)
{
    auto acl_array = ConvertType(value);
    MEMCPY_TO_BUF(&acl_array, sizeof(aclBoolArray*));
}

void AddParamToBuf(const at::TensorList& at_tensor_list)
{
    auto acl_tensor_list = ConvertType(at_tensor_list);
    MEMCPY_TO_BUF(&acl_tensor_list, sizeof(aclTensorList*));
}

void AddParamToBuf(const c10::optional<at::Tensor>& opt_tensor)
{
    aclTensor* acl_tensor = ConvertType(opt_tensor);
    MEMCPY_TO_BUF(&acl_tensor, sizeof(aclTensor*));
}

void AddParamToBuf(const c10::optional<at::IntArrayRef>& opt_array)
{
    aclIntArray* acl_array = ConvertType(opt_array);
    MEMCPY_TO_BUF(&acl_array, sizeof(aclIntArray*));
}

void AddParamToBuf(const c10::optional<at::Scalar>& opt_scalar)
{
    aclScalar* acl_scalar = ConvertType(opt_scalar);
    MEMCPY_TO_BUF(&acl_scalar, sizeof(aclScalar*));
}

void AddParamToBuf(const at::ScalarType scalar_type)
{
    aclDataType acl_data_type = ConvertType(scalar_type);
    MEMCPY_TO_BUF(&acl_data_type, sizeof(aclDataType));
}

void AddParamToBuf(const TensorWrapper& tensor_wrapper)
{
    auto acl_tensor = ConvertType(tensor_wrapper);
    MEMCPY_TO_BUF(&acl_tensor, sizeof(aclTensor*));
}

void AddParamToBuf(const TensorListWrapper& tensor_list_wrapper)
{
    auto acl_tensor_list = ConvertType(tensor_list_wrapper);
    MEMCPY_TO_BUF(&acl_tensor_list, sizeof(aclTensorList*));
}

void AddParamToBuf() {}

uint64_t CalcHashId()
{
    if (g_hashOffset == kHashBufMaxSize) {
        g_hashOffset = 0;
        return 0;
    }
    g_hashOffset = 0;
    return 0;
}

} // namespace common
} // namespace cann_ops_nn
