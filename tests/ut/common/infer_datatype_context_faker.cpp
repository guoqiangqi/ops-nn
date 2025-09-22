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

#include "infer_datatype_context_faker.h"

namespace gert {
InferDataTypeContextFaker& InferDataTypeContextFaker::operator=(InferDataTypeContextFaker&& faker)
{
    KernelRunContextHolder::operator=(std::move(faker));
    return *this;
}

InferDataTypeContextFaker::InferDataTypeContextFaker(InferDataTypeContextFaker&& faker)
    : KernelRunContextHolder(std::move(faker))
{}

InferDataTypeContextFaker& InferDataTypeContextFaker::SetOpType(const std::string opType)
{
    opType_ = opType;
    OpInferDataTypeContextBuilder::MutableOpInfo().OpType(opType.c_str()).OpName(opType.c_str());
    return *this;
}

InferDataTypeContextFaker& InferDataTypeContextFaker::IrInputNum(size_t inputNum)
{
    return *this;
}

InferDataTypeContextFaker& InferDataTypeContextFaker::NodeIoNum(size_t inputNum, size_t outputNum)
{
    OpInferDataTypeContextBuilder::MutableOpInfo().IONum(inputNum, outputNum);
    return *this;
}

InferDataTypeContextFaker& InferDataTypeContextFaker::IrInstanceNum(
    const std::vector<uint32_t>& inputInstanceNum, const std::vector<uint32_t>& outputInstanceNum)
{
    OpInferDataTypeContextBuilder::MutableOpInfo().IOInstanceNum(inputInstanceNum, outputInstanceNum);
    return *this;
}

InferDataTypeContextFaker& InferDataTypeContextFaker::IrInstanceNum(const std::vector<uint32_t>& instanceNum)
{
    return *this;
}

InferDataTypeContextFaker& InferDataTypeContextFaker::NodeInputTd(
    int32_t index, ge::DataType dtype, ge::Format originFormat, ge::Format storageFormat,
    const gert::StorageShape& shape)
{
    OpInferDataTypeContextBuilder::MutableOpInfo().SetInputTd(index, dtype, originFormat, storageFormat, shape);
    return *this;
}

InferDataTypeContextFaker& InferDataTypeContextFaker::NodeOutputTd(
    int32_t index, ge::DataType dtype, ge::Format originFormat, ge::Format storageFormat,
    const gert::StorageShape& shape)
{
    OpInferDataTypeContextBuilder::MutableOpInfo().SetOutputTd(index, dtype, originFormat, storageFormat, shape);
    return *this;
}

InferDataTypeContextFaker& InferDataTypeContextFaker::InputTensors(const std::vector<Tensor*>& inputTensors)
{
    return *this;
}

InferDataTypeContextFaker& InferDataTypeContextFaker::InputDataTypes(const std::vector<void*>& inputDataTypes)
{
    std::vector<ge::DataType*> inputDataTypesNew;
    for (auto& inputDataType : inputDataTypes) {
        inputDataTypesNew.push_back(reinterpret_cast<ge::DataType*>(inputDataType));
    }
    OpInferDataTypeContextBuilder::Inputs(inputDataTypesNew);
    return *this;
}

InferDataTypeContextFaker& InferDataTypeContextFaker::OutputDataTypes(const std::vector<void*>& outputDataTypes)
{
    std::vector<ge::DataType*> outputDataTypesNew;
    for (auto& outputDataType : outputDataTypes) {
        outputDataTypesNew.push_back(reinterpret_cast<ge::DataType*>(outputDataType));
    }
    OpInferDataTypeContextBuilder::Outputs(outputDataTypesNew);
    return *this;
}

InferDataTypeContextFaker& InferDataTypeContextFaker::NodeAttrs(
    const std::vector<std::pair<std::string, Ops::NN::AnyValue>>& attrs)
{
    for (auto& attrPair : attrs) {
        attrPair.second.SetAttr(attrPair.first, *this);
    }

    return *this;
}

KernelRunContextHolder InferDataTypeContextFaker::Build()
{
    if (opType_.empty()) {
        SetOpType("fakeOp");
    }

    inferDataTypeContextHolder_ = std::move(OpInferDataTypeContextBuilder::Build());
    SetContext(inferDataTypeContextHolder_.GetContext());
    return std::move(*this);
}
} // namespace gert
