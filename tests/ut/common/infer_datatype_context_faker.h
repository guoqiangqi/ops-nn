/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef OPS_NN_DEV_TESTS_UT_COMMON_INFER_DATATYPE_CONTEXT_FAKER_H
#define OPS_NN_DEV_TESTS_UT_COMMON_INFER_DATATYPE_CONTEXT_FAKER_H

#include <vector>
#include <string>

#include "kernel_run_context_holder.h"
#include "any_value.h"

namespace gert {
class InferDataTypeContextFaker : public OpInferDataTypeContextBuilder, public KernelRunContextHolder {
public:
    InferDataTypeContextFaker() = default;
    InferDataTypeContextFaker& operator=(InferDataTypeContextFaker&&);
    InferDataTypeContextFaker(InferDataTypeContextFaker&&);

    InferDataTypeContextFaker& SetOpType(const std::string opType);

    InferDataTypeContextFaker& IrInputNum(size_t inputNum);

    InferDataTypeContextFaker& NodeIoNum(size_t inputNum, size_t outputNum);

    InferDataTypeContextFaker& IrInstanceNum(
        const std::vector<uint32_t>& inputInstanceNum, const std::vector<uint32_t>& outputInstanceNum);

    InferDataTypeContextFaker& IrInstanceNum(const std::vector<uint32_t>& instanceNum);

    InferDataTypeContextFaker& NodeInputTd(
        int32_t index, ge::DataType dtype, ge::Format originFormat, ge::Format storageFormat,
        const gert::StorageShape& shape = {});

    InferDataTypeContextFaker& NodeOutputTd(
        int32_t index, ge::DataType dtype, ge::Format originFormat, ge::Format storageFormat,
        const gert::StorageShape& shape = {});

    template <typename T>
    InferDataTypeContextFaker& Attr(const std::string& attrName, T attr)
    {
        OpInferDataTypeContextBuilder::MutableOpInfo().Attr(AscendString(attrName.c_str()), attr);
        return *this;
    }

    InferDataTypeContextFaker& Attr(const std::string& attrName, const std::string& attr)
    {
        OpInferDataTypeContextBuilder::MutableOpInfo().Attr(attrName.c_str(), AscendString(attr.c_str()));
        return *this;
    }

    InferDataTypeContextFaker& InputTensors(const std::vector<Tensor*>& inputTensors);

    InferDataTypeContextFaker& InputDataTypes(const std::vector<void*>& inputDataTypes);

    InferDataTypeContextFaker& OutputDataTypes(const std::vector<void*>& outputDataTypes);

    InferDataTypeContextFaker& NodeAttrs(const std::vector<std::pair<std::string, Ops::NN::AnyValue>>& attrs);

    KernelRunContextHolder Build();
};
} // namespace gert
#endif // OPS_NN_DEV_TESTS_UT_COMMON_INFER_DATATYPE_CONTEXT_FAKER_H
