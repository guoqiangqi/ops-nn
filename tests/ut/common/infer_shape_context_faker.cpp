/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "infer_shape_context_faker.h"

namespace gert {
namespace {
void CopyTensor(const Tensor& source, Tensor& destination)
{
    auto placement = source.GetTensorData().GetPlacement();
    if (placement == kFollowing) {
        placement = kOnHost;
    }
    destination.SetData(TensorData(const_cast<void*>(source.GetAddr()), nullptr, source.GetSize(), placement));
    destination.SetDataType(source.GetDataType());
    destination.SetOriginFormat(source.GetOriginFormat());
    destination.SetStorageFormat(source.GetStorageFormat());
    destination.MutableOriginShape() = source.GetOriginShape();
    destination.MutableStorageShape() = source.GetStorageShape();
}
} // namespace

InferShapeContextFaker& InferShapeContextFaker::operator=(InferShapeContextFaker&& faker)
{
    KernelRunContextHolder::operator=(std::move(faker));
    return *this;
}

InferShapeContextFaker::InferShapeContextFaker(InferShapeContextFaker&& faker)
    : KernelRunContextHolder(std::move(faker))
{}

InferShapeContextFaker& InferShapeContextFaker::SetOpType(const std::string opType)
{
    opType_ = opType;
    OpInferShapeContextBuilder::OpType(opType.c_str()).OpName(opType.c_str());
    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::NodeIoNum(size_t inputNum, size_t outputNum)
{
    OpInferShapeContextBuilder::IONum(inputNum, outputNum);
    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::IrInputNum(size_t inputNum) { return *this; }

InferShapeContextFaker& InferShapeContextFaker::IrInstanceNum(const std::vector<uint32_t>& inputInstanceNum,
                                                              const std::vector<uint32_t>& outputInstanceNum)
{
    OpInferShapeContextBuilder::IOInstanceNum(inputInstanceNum, outputInstanceNum);
    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::IrInstanceNum(const std::vector<uint32_t>& instanceNum)
{
    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::NodeInputTd(int32_t index, ge::DataType dtype, ge::Format originFormat,
                                                            ge::Format storageFormat)
{
    while (inputTensors_.size() <= index) {
        inputTensors_.emplace_back(Tensor());
    }

    // 非空表示是Const Tensor，dtype已经有了
    if (inputTensors_[index].GetAddr() == nullptr) {
        inputTensors_[index].SetDataType(dtype);
    }
    inputTensors_[index].SetOriginFormat(originFormat);
    inputTensors_[index].SetStorageFormat(storageFormat);
    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::InputShapes(const std::initializer_list<Shape*>& inputShapes)
{
    return InputShapes(std::vector<Shape*>(inputShapes));
}

InferShapeContextFaker& InferShapeContextFaker::InputShapes(const std::initializer_list<StorageShape*>& inputShapes)
{
    return InputShapes(std::vector<StorageShape*>(inputShapes));
}

InferShapeContextFaker& InferShapeContextFaker::InputShapes(
    const std::initializer_list<InputShapeOrTensor>& inputShapes)
{
    size_t idx = 0;
    for (const auto& input : inputShapes) {
        if (input.type != InputShapeOrTensor::Type::kNull) {
            while (inputTensors_.size() <= idx) {
                inputTensors_.emplace_back(Tensor());
            }

            auto& tensor = inputTensors_[idx];
            switch (input.type) {
                case InputShapeOrTensor::Type::kShape:
                    if (input.shape != nullptr) {
                        tensor.MutableStorageShape() = *input.shape;
                        tensor.MutableOriginShape() = *input.shape;
                    }
                    break;
                case InputShapeOrTensor::Type::kStorageShape:
                    if (input.storageShape != nullptr) {
                        tensor.MutableStorageShape() = input.storageShape->GetStorageShape();
                        tensor.MutableOriginShape() = input.storageShape->GetOriginShape();
                    }
                    break;
                case InputShapeOrTensor::Type::kTensor:
                    if (input.tensor != nullptr) {
                        CopyTensor(*input.tensor, tensor);
                    }
                    break;
                case InputShapeOrTensor::Type::kNull:
                    break;
                default:
                    break;
            }
        }
        ++idx;
    }
    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::InputShapes(const std::vector<Shape*>& inputShapes)
{
    for (size_t idx = 0; idx < inputShapes.size(); ++idx) {
        if (inputShapes[idx] != nullptr) {
            while (inputTensors_.size() <= idx) {
                inputTensors_.emplace_back(Tensor());
            }

            inputTensors_[idx].MutableStorageShape() = *inputShapes[idx];
            inputTensors_[idx].MutableOriginShape() = *inputShapes[idx];
        }
    }

    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::InputShapes(const std::vector<StorageShape*>& inputShapes)
{
    for (size_t idx = 0; idx < inputShapes.size(); ++idx) {
        if (inputShapes[idx] != nullptr) {
            while (inputTensors_.size() <= idx) {
                inputTensors_.emplace_back(Tensor());
            }

            inputTensors_[idx].MutableStorageShape() = inputShapes[idx]->MutableStorageShape();
            inputTensors_[idx].MutableOriginShape() = inputShapes[idx]->MutableOriginShape();
        }
    }

    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::InputShapes(const std::vector<void*>& inputShapes)
{
    for (size_t idx = 0; idx < inputShapes.size(); ++idx) {
        if (inputShapes[idx] == nullptr) {
            continue;
        }
        while (inputTensors_.size() <= idx) {
            inputTensors_.emplace_back(Tensor());
        }

        // This overload is retained for legacy shape-only vectors. Never inspect the pointer as a Tensor.
        const auto* shape = static_cast<const Shape*>(inputShapes[idx]);
        inputTensors_[idx].MutableStorageShape() = *shape;
        inputTensors_[idx].MutableOriginShape() = *shape;
    }
    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::NodeOutputTd(int32_t index, ge::DataType dtype, ge::Format originFormat,
                                                             ge::Format storageFormat)
{
    OpInferShapeContextBuilder::OutputTensorDesc(index, dtype, originFormat, storageFormat);
    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::InputTensors(const std::vector<Tensor*>& inputTensors)
{
    for (size_t idx = 0; idx < inputTensors.size(); ++idx) {
        if (inputTensors[idx] == nullptr) {
            continue;
        }
        while (inputTensors_.size() <= idx) {
            inputTensors_.emplace_back(Tensor());
        }
        if (inputTensors[idx] != &inputTensors_[idx]) {
            CopyTensor(*inputTensors[idx], inputTensors_[idx]);
        }
    }

    std::vector<Tensor*> ownedInputTensors;
    ownedInputTensors.reserve(inputTensors_.size());
    for (auto& inputTensor : inputTensors_) {
        ownedInputTensors.push_back(&inputTensor);
    }
    OpInferShapeContextBuilder::InputTensors(ownedInputTensors);
    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::OutputShapes(const std::initializer_list<Shape*>& outputShapes)
{
    // 输出shape在这里是出参，不需要传入，这里兼容老用例，提供空实现
    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::OutputShapes(const std::initializer_list<StorageShape*>& outputShapes)
{
    // 输出shape在这里是出参，不需要传入，这里兼容老用例，提供空实现
    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::OutputShapes(const std::vector<Shape*>& outputShapes)
{
    // 输出shape在这里是出参，不需要传入，这里兼容老用例，提供空实现
    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::OutputShapes(const std::vector<StorageShape*>& outputShapes)
{
    // 输出shape在这里是出参，不需要传入，这里兼容老用例，提供空实现
    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::OutputShapes(const std::vector<void*>& outputShapes)
{
    // 输出shape在这里是出参，不需要传入，这里兼容老用例，提供空实现
    return *this;
}

InferShapeContextFaker& InferShapeContextFaker::NodeAttrs(
    const std::vector<std::pair<std::string, Ops::NN::AnyValue>>& attrs)
{
    for (auto& attrPair : attrs) {
        attrPair.second.SetAttr(attrPair.first, *this);
    }

    return *this;
}

KernelRunContextHolder InferShapeContextFaker::Build()
{
    if (opType_.empty()) {
        SetOpType("fakeOp");
    }

    // InputShapes信息不全，需要NodeInputTd收集齐信息后在build之前传入Tensor
    std::vector<Tensor*> inputTensorsPtr;
    for (size_t idx = 0; idx < inputTensors_.size(); ++idx) {
        inputTensorsPtr.push_back(&(inputTensors_[idx]));
    }
    InputTensors(inputTensorsPtr);

    inferShapeContextHolder_ = std::move(OpInferShapeContextBuilder::Build());
    SetContext(inferShapeContextHolder_.GetContext());
    return std::move(*this);
}
} // namespace gert
