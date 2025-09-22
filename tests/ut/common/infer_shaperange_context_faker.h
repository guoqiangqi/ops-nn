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

#ifndef OPS_NN_DEV_TESTS_UT_COMMON_INFER_SHAPERANGE_CONTEXT_FAKER_H
#define OPS_NN_DEV_TESTS_UT_COMMON_INFER_SHAPERANGE_CONTEXT_FAKER_H

#include <vector>
#include <string>

#include "kernel_run_context_holder.h"
#include "any_value.h"

namespace gert {
class InferShapeRangeContextFaker : public OpInferShapeRangeContextBuilder, public KernelRunContextHolder {
public:
    InferShapeRangeContextFaker() = default;
    InferShapeRangeContextFaker& operator=(InferShapeRangeContextFaker&&);
    InferShapeRangeContextFaker(InferShapeRangeContextFaker&&);

    InferShapeRangeContextFaker& SetOpType(const std::string opType);

    InferShapeRangeContextFaker& IrInputNum(size_t inputNum);

    InferShapeRangeContextFaker& NodeIoNum(size_t inputNum, size_t outputNum);

    InferShapeRangeContextFaker& IrInstanceNum(const std::vector<uint32_t>& instanceNum);

    InferShapeRangeContextFaker& NodeInputTd(
        int32_t index, ge::DataType dtype, ge::Format originFormat, ge::Format storageFormat,
        const gert::StorageShape& shape = {});

    InferShapeRangeContextFaker& NodeOutputTd(
        int32_t index, ge::DataType dtype, ge::Format originFormat, ge::Format storageFormat);

    template <typename T>
    InferShapeRangeContextFaker& Attr(const std::string& attrName, T attr)
    {
        OpInferShapeRangeContextBuilder::MutableOpInfo().Attr(AscendString(attrName.c_str()), attr);
        return *this;
    }

    InferShapeRangeContextFaker& Attr(const std::string& attrName, const std::string& attr)
    {
        OpInferShapeRangeContextBuilder::MutableOpInfo().Attr(attrName.c_str(), AscendString(attr.c_str()));
        return *this;
    }

    InferShapeRangeContextFaker& InputTensors(const std::vector<Range<Tensor>*>& inputTensors);

    InferShapeRangeContextFaker& InputShapeRanges(const std::vector<Range<Shape>*>& inputShapeRanges);

    InferShapeRangeContextFaker& OutputShapeRanges(const std::vector<Range<Shape>*>& outputShapeRanges);

    InferShapeRangeContextFaker& NodeAttrs(const std::vector<std::pair<std::string, Ops::NN::AnyValue>>& attrs);

    KernelRunContextHolder Build();
};
} // namespace gert
#endif // OPS_NN_DEV_TESTS_UT_COMMON_INFERSHAPERANGE_CONTEXT_FAKER_H
