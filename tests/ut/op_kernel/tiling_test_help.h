/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file tiling_test_help.h
 */

#ifndef TILING_TEST_HELP_H_
#define TILING_TEST_HELP_H_

#include <cstdint>
#include <string>
#include <vector>
#include <stdint.h>
#include <memory>

namespace TilingTestHelp
{
template <typename T>
std::string ToString(void* buf, size_t size)
{
    std::string result;
    const T* data = reinterpret_cast<const T*>(buf);
    size_t len = size / sizeof(T);
    for (size_t i = 0; i < len; i++) {
        result += std::to_string(data[i]);
        result += " ";
    }
    return result;
}

int64_t ShapeSize(const std::vector<int64_t>& shape);

// 属性值的类型
struct AttrValueUnion {
    int64_t ivalue;
    bool bvalue;
    float fvalue;
    std::string svalue;
    std::vector<int64_t> livalue;
    std::vector<bool> lbvalue;
    std::vector<float> lfvalue;
    std::vector<std::vector<int64_t>> llivalue;
};
// 形状成员变量
struct ShapeEx {
    std::vector<int64_t> dims;
    int dtype;
    int format;
};

struct AttrInfo {
    std::string name;
    int dtype;
    AttrValueUnion value;
};

// 定义枚举类型，表示支持的类型
enum ConstType {
    TNone,    // 空类型
    TFloat,   // float
    TInt32,   // int32_t
    TInt64,   // int64_t
    TUInt32,  // uint32_t
    TUInt64   // uint64_t
};

// 定义枚举类型，表示支持的类型
enum ValueType {
    VT_INT,
    VT_BOOL,
    VT_FLOAT,
    VT_STRING,
    VT_LIST_INT,
    VT_LIST_BOOL,
    VT_LIST_FLOAT,
    VT_LIST_LIST_INT,
};

class ParamManager
{
public:
    // 构造函数
    ParamManager();

    // 析构函数
    ~ParamManager();
    bool Init(size_t inCount, size_t outCount);
    void GetOutputShapes(std::vector<ShapeEx>& outShapes) const;
    void GetAttrs(std::vector<AttrInfo>& attrinfos) const;
    void GetInputShapes(std::vector<ShapeEx>& inShapes, std::vector<uint32_t>& ir, std::vector<uint8_t*>& tensors,
                        std::vector<ConstType>& mask) const;

    // 添加输入形状
    void AddInputShape(const std::vector<int64_t>& dims, int dtype, int format);
    // 添加多个输入形状
    void AddMultiInputShape(const std::vector<std::vector<int64_t>>& shapedims, int dtype, int format);
    // 模板函数：支持 int32_t, int64_t, uint32_t, uint64_t
    void AddConstInput(const std::vector<float>& value);
    void AddConstInput(const std::vector<int32_t>& value);
    void AddConstInput(const std::vector<int64_t>& value);
    void AddConstInput(const std::vector<uint32_t>& value);
    void AddConstInput(const std::vector<uint64_t>& value);
    // 添加输出形状
    void AddOutputShape(const std::vector<int64_t>& dims, int dtype, int format);
    // 添加属性（支持多种类型）
    void AddAttr(const std::string& name, int64_t value);
    void AddAttr(const std::string& name, bool value);
    void AddAttr(const std::string& name, float value);
    void AddAttr(const std::string& name, const std::string& value);
    void AddAttr(const std::string& name, const char* value);
    void AddAttr(const std::string& name, const std::vector<int64_t>& value);
    void AddAttr(const std::string& name, const std::vector<bool>& value);
    void AddAttr(const std::string& name, const std::vector<float>& value);
    void AddAttr(const std::string& name, const std::vector<std::vector<int64_t>>& value);

    // 打印所有信息（用于调试）
    void PrintInfo() const;
    size_t GetInputCount() const
    {
        return inputShapes_.size();
    }
    size_t GetOutputCount() const
    {
        return outputShapes_.size();
    }

    const auto& GetAttrs() const
    {
        return attrs_;
    }

private:
    // 存储输入形状
    std::vector<ShapeEx> inputShapes_;
    // 存储输出形状
    std::vector<ShapeEx> outputShapes_;
    std::vector<uint32_t> irnum_;
    std::vector<uint8_t*> constTensors_;
    std::vector<ConstType> constMask_;

    // 存储属性
    std::vector<AttrInfo> attrs_;
};

struct TilingInfo {
    int64_t tilingKey = -1;
    std::vector<int64_t> workspaceSizes;
    std::unique_ptr<uint8_t[]> tilingData;
    size_t tilingDataSize = 0;
    size_t blockNum = 0;
};

// socVersion的名称如："Ascend910B1";
bool DoTiling(const std::string& opType, const ParamManager& manager, TilingInfo& tilingInfo,
              const std::string& socVersion, const std::string& compileInfoJson = "{}");

}  // namespace TilingTestHelp
#endif  // TILING_TEST_HELP_H_