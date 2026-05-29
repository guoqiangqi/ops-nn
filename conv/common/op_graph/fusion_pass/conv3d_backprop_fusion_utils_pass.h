/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_FUSION_UTILS_PASS_H
#define CONV3D_BACKPROP_FUSION_UTILS_PASS_H

#include <algorithm>
#include <map>
#include <set>
#include <vector>
#include <string>

#include "ge/es_graph_builder.h"
#include "ge/es_tensor_holder.h"
#include "ge/ge_utils.h"
#include "ge/compliant_node_builder.h"
#include "platform/platform_info.h"
#include "platform/soc_spec.h"

namespace ops {
namespace Conv3DBackpropFusionUtils {

using ge::AscendString;
using ge::DataType;
using ge::Format;
using ge::GNode;
using ge::Shape;
using ge::TensorDesc;
using ge::es::EsGraphBuilder;
using ge::es::EsTensorHolder;

// Conv3D Backprop 公共常量定义
constexpr int32_t CONV3D_DIM_LENGTH = 5;
constexpr int32_t OUTPUT_INDEX = 0;
constexpr int32_t OUT_BACKPROP_INDEX = 2;
constexpr int64_t HF32_PRECISION_MODE_INT = 0x40;

// NDHWC格式的维度索引
constexpr int64_t N_DIM_NDHWC_INDEX = 0;
constexpr int64_t D_DIM_NDHWC_INDEX = 1;
constexpr int64_t H_DIM_NDHWC_INDEX = 2;
constexpr int64_t W_DIM_NDHWC_INDEX = 3;
constexpr int64_t C_DIM_NDHWC_INDEX = 4;

// NCDHW格式的维度索引
constexpr int64_t N_DIM_NCDHW_INDEX = 0;
constexpr int64_t C_DIM_NCDHW_INDEX = 1;
constexpr int64_t D_DIM_NCDHW_INDEX = 2;
constexpr int64_t H_DIM_NCDHW_INDEX = 3;
constexpr int64_t W_DIM_NCDHW_INDEX = 4;

// DHWCN格式的维度索引
constexpr int64_t D_DIM_DHWCN_INDEX = 0;
constexpr int64_t H_DIM_DHWCN_INDEX = 1;
constexpr int64_t W_DIM_DHWCN_INDEX = 2;
constexpr int64_t C_DIM_DHWCN_INDEX = 3;
constexpr int64_t N_DIM_DHWCN_INDEX = 4;

// 支持的SOC列表
const std::map<std::string, NpuArch> SUPPORT_SOC_LIST = {
    {"Ascend950", NpuArch::DAV_3510},
    {"MC62CM12A", NpuArch::DAV_3510}
};

// 支持的数据类型
const std::set<DataType> SUPPORTED_DTYPES = {
    DataType::DT_BF16,
    DataType::DT_FLOAT16,
    DataType::DT_FLOAT
};

// Transpose排列常量
const std::vector<int32_t> FILTER_TRANSPOSE_PERM = {4, 3, 0, 1, 2};  // DHWCN -> NCDHW
const std::vector<int32_t> DEDY_TRANSPOSE_PERM = {0, 4, 1, 2, 3};    // NDHWC -> NCDHW
const std::vector<int32_t> OUTPUT_TRANSPOSE_PERM = {0, 2, 3, 4, 1};  // NCDHW -> NDHWC

// Shape白名单
const std::vector<std::vector<int64_t>> OUTPUT_SHAPE_WHITELIST = {
    {256, 1, 8, 8, 512},   {256, 1, 32, 32, 128}, {256, 1, 8, 8, 1024},  {256, 1, 16, 16, 256},
    {256, 1, 64, 64, 64},  {256, 1, 32, 32, 256}, {256, 1, 64, 64, 128}, {256, 1, 128, 128, 3},
    {256, 1, 16, 16, 512}, {64, 1, 32, 32, 128},  {64, 1, 64, 64, 32}
};

const std::vector<std::vector<int64_t>> FILTER_SHAPE_WHITELIST = {
    {1, 4, 4, 512, 1037}, {1, 4, 4, 128, 269}, {1, 4, 4, 1024, 1037}, {1, 4, 4, 256, 525},
    {1, 4, 4, 64, 141},   {1, 4, 4, 256, 781}, {1, 4, 4, 128, 397},   {1, 4, 4, 3, 205},
    {1, 4, 4, 512, 1549}, {1, 5, 5, 128, 256}, {1, 5, 5, 32, 128}
};

const std::vector<std::vector<int64_t>> DEDY_SHAPE_WHITELIST = {
    {256, 1, 4, 4, 1037},  {256, 1, 16, 16, 269}, {256, 1, 4, 4, 1037},  {256, 1, 8, 8, 525},
    {256, 1, 32, 32, 141}, {256, 1, 16, 16, 781}, {256, 1, 32, 32, 397}, {256, 1, 64, 64, 205},
    {256, 1, 8, 8, 1549},  {64, 1, 16, 16, 256},  {64, 1, 32, 32, 128}
};

// Conv3DBackpropInput算子类型
const AscendString CONV3D_BACKPROP_INPUT = "Conv3DBackpropInput";
const AscendString CONV3D_BACKPROP_FILTER = "Conv3DBackpropFilter";

// Conv3DBackprop属性结构体
struct Conv3DBackpropAttrs {
    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    int64_t groups = 0;
    std::string dataFormat;
    int64_t opImplModeEnum = 0;
    bool hf32 = false;

    void Reset()
    {
        strides.clear();
        pads.clear();
        dilations.clear();
        groups = 0;
        dataFormat = "";
        opImplModeEnum = 0;
        hf32 = false;
    }
};

// Conv3DBackprop描述信息结构体
struct Conv3DBackpropDescInfo {
    TensorDesc input0Desc;   // input_size (InputV2) 或 x (FilterV2)
    TensorDesc input1Desc;   // filter (InputV2) 或 filter_size (FilterV2)
    TensorDesc outBackpropDesc;
    TensorDesc outputDesc;
};

/**
 * Conv3DBackprop融合规则工具类
 * 提供Transpose创建、Shape计算、白名单检查等公共方法
 */
class Conv3DBackpropFusionUtilsPass {
public:
    /**
     * 计算Transpose后的Shape
     * @param inputShape 输入Shape
     * @param perm 转置排列
     * @return 转置后的Shape
     */
    static std::vector<int64_t> CalcTransposeShape(
        const std::vector<int64_t>& inputShape,
        const std::vector<int32_t>& perm);

    /**
     * NDHWC格式转NCDHW格式
     * @param ndhwc NDHWC格式的Shape
     * @return NCDHW格式的Shape
     */
    static std::vector<int64_t> NdHwcToNcdhw(const std::vector<int64_t>& ndhwc);

    /**
     * 设置Placeholder节点的输出描述
     * @param tensorHolder TensorHolder对象
     * @param idx 输出索引
     * @param desc Tensor描述
     */
    static void SetPlaceholderDesc(
        EsTensorHolder& tensorHolder,
        int64_t idx,
        const TensorDesc& desc);

    /**
     * 检查Shape是否在白名单中
     * @param shape 待检查的Shape
     * @param whitelist 白名单列表
     * @return 是否在白名单中
     */
    static bool InWhitelist(
        const std::vector<int64_t>& shape,
        const std::vector<std::vector<int64_t>>& whitelist);

    /**
     * 检查SOC和Intrinsic是否支持
     * @param supportSocList 支持的SOC列表
     * @param npuArch 输出的NPU架构
     * @return 是否支持
     */
    static bool CheckSocAndIntrinsic(
        const std::map<std::string, NpuArch>& supportSocList,
        NpuArch& npuArch);

    /**
     * 检查数据类型是否支持
     * @param dtype 数据类型
     * @param supportedDtypes 支持的数据类型集合
     * @return 是否支持
     */
    static bool IsSupportedDtype(
        DataType dtype,
        const std::set<DataType>& supportedDtypes);

    /**
     * 创建Transpose节点
     * @param builder Graph构建器
     * @param input 输入Tensor
     * @param perm 转置排列
     * @param name 节点名称
     * @param format 输出格式
     * @param output 输出Tensor
     * @param outDesc 输出Tensor描述
     * @param opType 算子类型（用于日志）
     * @return 是否成功创建
     */
    static bool CreateTransposeNode(
        EsGraphBuilder& builder,
        const EsTensorHolder& input,
        const std::vector<int32_t>& perm,
        const std::string& name,
        Format format,
        EsTensorHolder& output,
        TensorDesc& outDesc,
        const AscendString& opType);

    /**
     * 数据类型转短字符串
     * @param dtype 数据类型
     * @return 短字符串表示
     */
    static std::string DtypeToShortString(DataType dtype);
};

} // namespace Conv3DBackpropFusionUtils
} // namespace ops

#endif // CONV3D_BACKPROP_FUSION_UTILS_PASS_H