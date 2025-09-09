/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#include "tiling_test_help.h"
#include <iostream>
#include <cstring>
#include <type_traits>  // 用于类型检查
#include "register/op_tiling_registry.h"
#include "test_common.h"
#include "ut_op_util.h"
#include "register/op_impl_registry.h"
#include "register/op_impl_registry_base.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "runtime/storage_shape.h"
#include "runtime/infer_shape_context.h"
#include "runtime/tiling_context.h"
#include "runtime/kernel_context.h"
#include "runtime/tiling_data.h"
#include "graph/utils/op_desc_utils.h"
// #include "op_tiling/auto_tiling_rt2.h"

using namespace std;
using namespace ge;

namespace TilingTestHelp
{
constexpr size_t TENSOR_SIZE = sizeof(gert::Tensor);

// 构造函数实现
ParamManager::ParamManager()
{
    std::cout << "ParamManager constructed!" << std::endl;
}

int64_t ShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

// init函数实现
bool ParamManager::Init(size_t inCount, size_t outCount)
{
    std::cout << "ParamManager Init!" << std::endl;
    inputShapes_.reserve(inCount);
    outputShapes_.reserve(outCount);
}

// 析构函数实现
ParamManager::~ParamManager()
{
    std::cout << "ParamManager destroyed!" << constTensors_.size() << std::endl;
    for (size_t i = 0; i < constTensors_.size(); i++) {
        delete[] constTensors_[i];
    }
}

void ParamManager::AddInputShape(const std::vector<int64_t>& dims, int dtype, int format)
{
    ShapeEx shape;
    shape.dims = dims;
    shape.dtype = dtype;
    shape.format = format;
    inputShapes_.push_back(shape);
    irnum_.push_back(1);
    constMask_.push_back(TNone);
}

void ParamManager::AddConstInput(const std::vector<float>& value)
{
    ShapeEx shape;
    shape.dims = {static_cast<int64_t>(value.size())};
    shape.format = 0;
    shape.dtype = TFloat;
    constMask_.push_back(TFloat);
    inputShapes_.push_back(shape);
    irnum_.push_back(1);
    size_t size = value.size() * sizeof(float);
    uint8_t* constTensor = new uint8_t[TENSOR_SIZE + size];
    std::memcpy(constTensor + TENSOR_SIZE, value.data(), size);
    constTensors_.push_back(constTensor);
}

void ParamManager::AddConstInput(const std::vector<int32_t>& value)
{
    ShapeEx shape;
    shape.dims = {static_cast<int64_t>(value.size())};
    shape.format = 0;
    shape.dtype = TInt32;
    constMask_.push_back(TInt32);
    inputShapes_.push_back(shape);
    irnum_.push_back(1);
    size_t size = value.size() * sizeof(int32_t);
    uint8_t* constTensor = new uint8_t[TENSOR_SIZE + size];
    std::memcpy(constTensor + TENSOR_SIZE, value.data(), size);
    constTensors_.push_back(constTensor);
}

void ParamManager::AddConstInput(const std::vector<int64_t>& value)
{
    ShapeEx shape;
    shape.dims = {static_cast<int64_t>(value.size())};
    shape.format = 0;
    shape.dtype = TInt64;
    constMask_.push_back(TInt64);
    inputShapes_.push_back(shape);
    irnum_.push_back(1);
    size_t size = value.size() * sizeof(int64_t);
    uint8_t* constTensor = new uint8_t[TENSOR_SIZE + size];
    std::memcpy(constTensor + TENSOR_SIZE, value.data(), size);
    constTensors_.push_back(constTensor);
}

void ParamManager::AddConstInput(const std::vector<uint32_t>& value)
{
    ShapeEx shape;
    shape.dims = {static_cast<int64_t>(value.size())};
    shape.format = 0;
    shape.dtype = TUInt32;
    constMask_.push_back(TUInt32);
    inputShapes_.push_back(shape);
    irnum_.push_back(1);
    size_t size = value.size() * sizeof(uint32_t);
    uint8_t* constTensor = new uint8_t[TENSOR_SIZE + size];
    std::memcpy(constTensor + TENSOR_SIZE, value.data(), size);
    constTensors_.push_back(constTensor);
}

void ParamManager::AddConstInput(const std::vector<uint64_t>& value)
{
    ShapeEx shape;
    shape.dims = {static_cast<int64_t>(value.size())};
    shape.format = 0;
    shape.dtype = TUInt64;
    constMask_.push_back(TUInt64);
    inputShapes_.push_back(shape);
    irnum_.push_back(1);
    size_t size = value.size() * sizeof(uint64_t);
    uint8_t* constTensor = new uint8_t[TENSOR_SIZE + size];
    std::memcpy(constTensor + TENSOR_SIZE, value.data(), size);
    constTensors_.push_back(constTensor);
}

void ParamManager::AddOutputShape(const std::vector<int64_t>& dims, int dtype, int format)
{
    ShapeEx shape;
    shape.dims = dims;
    shape.dtype = dtype;
    shape.format = format;
    outputShapes_.push_back(shape);
}

// 打印所有信息（用于调试）
void ParamManager::PrintInfo() const
{
    std::cout << "PrintInfo input = " << inputShapes_.size() << std::endl;
    std::cout << "PrintInfo output = " << outputShapes_.size() << std::endl;
    std::cout << "PrintInfo irnum_ = " << irnum_.size() << std::endl;
    for (auto n : irnum_) {
        std::cout << " " << n;
    }
    std::cout << std::endl;
    std::cout << "PrintInfo constMask_ = " << constMask_.size() << std::endl;
    for (auto n : constMask_) {
        std::cout << " " << n;
    }
    std::cout << std::endl;
    std::cout << "Attributes:\n";
    for (const auto& info : attrs_) {
        std::cout << "  " << info.name << ": ";
        if (info.dtype == VT_INT) {
            // 尝试访问 int 类型的值（会抛出异常）
            std::cout << (info.value.ivalue) << std::endl;
        } else if (info.dtype == VT_BOOL) {
            std::cout << (info.value.bvalue) << std::endl;
        } else if (info.dtype == VT_STRING) {
            std::cout << (info.value.svalue) << std::endl;
        }
    }
}

// 添加多个输入形状
void ParamManager::AddMultiInputShape(const std::vector<std::vector<int64_t>>& shapedims, int dtype, int format)
{
    for (const auto& dims : shapedims) {
        inputShapes_.push_back({dims, dtype, format});
    }
    irnum_.push_back(shapedims.size());
    constMask_.resize(constMask_.size() + shapedims.size(), TNone);
}

// 添加属性（int64_t）
void ParamManager::AddAttr(const std::string& name, int64_t value)
{
    AttrValueUnion attr;
    attr.ivalue = value;
    attrs_.push_back({name, VT_INT, attr});
}

// 添加属性（bool）
void ParamManager::AddAttr(const std::string& name, bool value)
{
    AttrValueUnion attr;
    attr.bvalue = value;
    attrs_.push_back({name, VT_BOOL, attr});
}

// 添加属性（float）
void ParamManager::AddAttr(const std::string& name, float value)
{
    AttrValueUnion attr;
    attr.fvalue = value;
    attrs_.push_back({name, VT_FLOAT, attr});
}

// 添加属性（string）
void ParamManager::AddAttr(const std::string& name, const std::string& value)
{
    AttrValueUnion attr;
    attr.svalue = value;
    attrs_.push_back({name, VT_STRING, attr});
}

// 添加属性（char*）
void ParamManager::AddAttr(const std::string& name, const char* value)
{
    AttrValueUnion attr;
    attr.svalue = std::string(value);
    attrs_.push_back({name, VT_STRING, attr});
}

// 添加属性（vector<int64_t>）
void ParamManager::AddAttr(const std::string& name, const std::vector<int64_t>& value)
{
    AttrValueUnion attr;
    attr.livalue = value;
    attrs_.push_back({name, VT_LIST_INT, attr});
}

// 添加属性（vector<bool>）
void ParamManager::AddAttr(const std::string& name, const std::vector<bool>& value)
{
    AttrValueUnion attr;
    attr.lbvalue = value;
    attrs_.push_back({name, VT_LIST_BOOL, attr});
}

// 添加属性（vector<float>）
void ParamManager::AddAttr(const std::string& name, const std::vector<float>& value)
{
    AttrValueUnion attr;
    attr.lfvalue = value;
    attrs_.push_back({name, VT_LIST_FLOAT, attr});
}

// 添加属性（vector<vector<int64_t>>）
void ParamManager::AddAttr(const std::string& name, const std::vector<std::vector<int64_t>>& value)
{
    AttrValueUnion attr;
    attr.llivalue = value;
    attrs_.push_back({name, VT_LIST_LIST_INT, attr});
}

// GetOutputShapes
void ParamManager::GetOutputShapes(std::vector<ShapeEx>& outShapes) const
{
    outShapes = outputShapes_;
}

// GetAttrs
void ParamManager::GetAttrs(std::vector<AttrInfo>& attrinfos) const
{
    attrinfos = attrs_;
}

// GetInputShapes
void ParamManager::GetInputShapes(std::vector<ShapeEx>& inShapes, std::vector<uint32_t>& ir,
                                  std::vector<uint8_t*>& tensors, std::vector<ConstType>& mask) const
{
    inShapes = inputShapes_;
    ir = irnum_;
    tensors = constTensors_;
    mask = constMask_;
}

static ge::graphStatus DoTilingParse(const std::string optype, std::string json_str, void* compile_info,
                                     fe::PlatFormInfos& platforminfo)
{
    if (gert::OpImplRegistry::GetInstance().GetOpImpl(optype.c_str()) == nullptr) {
        std::cout << "GetOpImpl failed" << std::endl;
        return ge::GRAPH_FAILED;
    }
    auto tiling_prepare_func = gert::OpImplRegistry::GetInstance().GetOpImpl(optype.c_str())->tiling_parse;
    if (tiling_prepare_func == nullptr) {
        std::cout << "Get tiling_prepare_func failed" << std::endl;
        return ge::GRAPH_FAILED;
    }
    char* js_buf = new char[1 + json_str.length()];
    if (js_buf == nullptr)
        return ge::GRAPH_FAILED;
    strcpy(js_buf, json_str.c_str());

    auto holder = gert::KernelRunContextFaker()
                      .KernelIONum(2, 1)
                      .Inputs({js_buf, &platforminfo})
                      .Outputs({compile_info})
                      .Build();
    ge::graphStatus res = tiling_prepare_func(holder.GetContext<gert::KernelContext>());
    delete[] js_buf;
    return res;
}

// socVersion的名称如："Ascend910B1";
bool DoTiling(const std::string& opType, const ParamManager& manager, TilingInfo& tilingInfo,
              const std::string& socVersion, const std::string& compileInfoJson)
{
    // 存储输入形状
    std::vector<ShapeEx> inputShapes;
    // 存储输出形状
    std::vector<ShapeEx> outputShapes;
    std::vector<uint32_t> irnum;
    std::vector<uint8_t*> const_tensors;
    std::vector<ConstType> constMask;

    // 存储属性
    const std::vector<AttrInfo>& attrs = manager.GetAttrs();
    std::vector<char> compileInfo(20480);
    manager.GetOutputShapes(outputShapes);
    manager.GetInputShapes(inputShapes, irnum, const_tensors, constMask);

    fe::OptionalInfos optionInfo;
    fe::PlatFormInfos platforminfo;
    if (fe::PlatformInfoManager::GeInstance().InitializePlatformInfo() != ge::GRAPH_SUCCESS) {
        std::cout << "InitializePlatformInfo failed" << std::endl;
        return ge::GRAPH_FAILED;
    }

    if (fe::PlatformInfoManager::GeInstance().GetPlatformInfos(socVersion, platforminfo, optionInfo) !=
        ge::GRAPH_SUCCESS) {
        std::cout << "GetPlatformInfos failed" << std::endl;
        return ge::GRAPH_FAILED;
    }

    if (DoTilingParse(opType, compileInfoJson, compileInfo.data(), platforminfo) != ge::GRAPH_SUCCESS) {
        return false;
    }
    size_t input_size = inputShapes.size();
    size_t output_size = outputShapes.size();

    // tiling data
    auto tilingBuff = gert::TilingData::CreateCap(20480);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(100);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    auto faker = gert::TilingContextFaker()
                     .SetOpType(opType)
                     .NodeIoNum(input_size, output_size)
                     .TilingData(tilingBuff.get())
                     .PlatformInfo(&platforminfo)
                     .CompileInfo(compileInfo.data())
                     .Workspace(ws_size)
                     .IrInstanceNum(irnum);

    std::vector<gert::StorageShape> input_shapes(input_size);
    std::vector<void*> input_shapes_ref(input_size);
    if (input_size > 0) {
        for (size_t i = 0, j = 0; i < input_size; i++) {
            ConstType mask = constMask[i];
            if (mask == TNone) {
                gert::StorageShape& shape = input_shapes[i];
                ShapeEx& shapex = inputShapes[i];
                faker =
                    faker.NodeInputTd(i, static_cast<ge::DataType>(shapex.dtype),
                                      static_cast<ge::Format>(shapex.format), static_cast<ge::Format>(shapex.format));
                for (int64_t dim : shapex.dims) {
                    shape.MutableOriginShape().AppendDim(dim);
                    shape.MutableStorageShape().AppendDim(dim);
                }
                input_shapes_ref[i] = &shape;
            } else {
                gert::StorageShape& shape = input_shapes[i];
                ShapeEx& shapex = inputShapes[i];
                int64_t value_size = 1;
                for (int64_t dim : shapex.dims) {
                    shape.MutableOriginShape().AppendDim(dim);
                    shape.MutableStorageShape().AppendDim(dim);
                    value_size *= dim;
                }
                size_t size = 0;
                ge::DataType const_dtype;
                switch (shapex.dtype) {
                    case TFloat:
                        const_dtype = ge::DT_FLOAT;
                        size = value_size * sizeof(float);
                        break;
                    case TInt32:
                        const_dtype = ge::DT_INT32;
                        size = value_size * sizeof(int32_t);
                        break;
                    case TInt64:
                        const_dtype = ge::DT_INT64;
                        size = value_size * sizeof(int64_t);
                        break;
                    case TUInt32:
                        const_dtype = ge::DT_UINT32;
                        size = value_size * sizeof(uint32_t);
                        break;
                    case TUInt64:
                        const_dtype = ge::DT_UINT64;
                        size = value_size * sizeof(uint64_t);
                        break;
                    default:
                        return false;
                }
                faker = faker.NodeInputTd(i, const_dtype, ge::FORMAT_ND, ge::FORMAT_ND);
                gert::Tensor tensor({{value_size}, {value_size}},                   // shape
                                    {ge::FORMAT_ND, ge::FORMAT_ND, {}},             // format
                                    (size > 0) ? gert::kFollowing : gert::kOnHost,  // placement
                                    const_dtype,                                    // dt
                                    nullptr);
                uint8_t* input_tensor = const_tensors[j++];
                std::memcpy(input_tensor, &tensor, sizeof(gert::Tensor));
                input_shapes_ref[i] = input_tensor;
            }
        }
        faker = faker.InputShapes(input_shapes_ref);
    }

    std::vector<gert::StorageShape> output_shapes(output_size);
    std::vector<void*> output_shapes_ref(output_size);
    if (output_size > 0) {
        for (size_t i = 0; i < output_size; i++) {
            gert::StorageShape& shape = output_shapes[i];
            ShapeEx& shapex = outputShapes[i];
            faker = faker.NodeOutputTd(i, static_cast<ge::DataType>(shapex.dtype),
                                       static_cast<ge::Format>(shapex.format), static_cast<ge::Format>(shapex.format));
            for (int64_t dim : shapex.dims) {
                shape.MutableOriginShape().AppendDim(dim);
                shape.MutableStorageShape().AppendDim(dim);
            }
            output_shapes_ref[i] = &shape;
        }
        faker = faker.OutputShapes(output_shapes_ref);
    }

    std::vector<std::pair<std::string, ge::AnyValue>> keys_to_value;
    std::pair<std::string, ge::AnyValue> p;
    if (attrs.size() > 0) {
        for (auto item : attrs) {
            p.first = item.name;
            switch (item.dtype) {
                case VT_BOOL: {
                    p.second = ge::AnyValue::CreateFrom<bool>(item.value.bvalue);
                } break;
                case VT_INT: {
                    p.second = ge::AnyValue::CreateFrom<int64_t>(item.value.ivalue);
                } break;
                case VT_FLOAT: {
                    p.second = ge::AnyValue::CreateFrom<float32_t>(item.value.fvalue);
                } break;
                case VT_STRING: {
                    p.second = ge::AnyValue::CreateFrom<std::string>(item.value.svalue);
                } break;
                case VT_LIST_INT: {
                    p.second = ge::AnyValue::CreateFrom<std::vector<int64_t>>(item.value.livalue);
                } break;
                case VT_LIST_FLOAT: {
                    p.second = ge::AnyValue::CreateFrom<std::vector<float32_t>>(item.value.lfvalue);
                } break;
                case VT_LIST_BOOL: {
                    p.second = ge::AnyValue::CreateFrom<std::vector<bool>>(item.value.lbvalue);
                } break;
                case VT_LIST_LIST_INT: {
                    p.second = ge::AnyValue::CreateFrom<std::vector<std::vector<int64_t>>>(item.value.llivalue);
                } break;
            }
            keys_to_value.push_back(p);
        }
        faker = faker.NodeAttrs(keys_to_value);
    }

    auto holder = faker.Build();

    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());

    if (impl == nullptr) {
        return false;
    }

    auto tiling_func = impl->tiling;
    if (tiling_func == nullptr) {
        return false;
    }

    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr) {
        return false;
    }

    auto ret = tiling_func(context);
    if (opType == "Renorm") {
        ge::char_t simplified_key[30];
        ge::graphStatus ret_simplified_key = 0;
        auto gen_simplified_key = impl->gen_simplifiedkey;
        ret_simplified_key = gen_simplified_key(context, simplified_key);
    }

    if (ret == ge::GRAPH_SUCCESS) {
        gert::TilingData* rawTilingData = reinterpret_cast<gert::TilingData*>(tilingBuff.get());
        tilingInfo.tilingData = std::make_unique<uint8_t[]>(rawTilingData->GetDataSize());
        tilingInfo.tilingDataSize = rawTilingData->GetDataSize();
        size_t workspaceCount = context->GetWorkspaceNum();
        if (workspaceCount > 0) {
            auto workSpaceSizes = context->GetWorkspaceSizes(workspaceCount);
            for (size_t i = 0; i < workspaceCount; i++) {
                tilingInfo.workspaceSizes.push_back(workSpaceSizes[i]);
            }
        }
        tilingInfo.tilingKey = context->GetTilingKey();
        tilingInfo.blockNum = context->GetBlockDim();
        std::memcpy(tilingInfo.tilingData.get(), rawTilingData->GetData(), rawTilingData->GetDataSize());
    }

    return ret == ge::GRAPH_SUCCESS;
}
}  // namespace TilingTestHelp