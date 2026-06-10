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

namespace ascend_ops_nn {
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

void AddParamToBuf(const at::ScalarType scalarType)
{
    aclDataType acl_data_type = ConvertType(scalarType);
    MEMCPY_TO_BUF(&acl_data_type, sizeof(aclDataType));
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
} // namespace ascend_ops_nn
