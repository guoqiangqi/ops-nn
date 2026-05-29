/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_FUSION_BASE_PASS_H
#define CONV3D_BACKPROP_FUSION_BASE_PASS_H

#include "conv3d_backprop_fusion_utils_pass.h"
#include "ge/fusion/pass/decompose_pass.h"

namespace ops {

/**
 * Conv3DBackprop融合规则基类
 * 用于适配InputV2和FilterV2的公共成员和方法
 */
class __attribute__((visibility("default"))) Conv3DBackpropFusionBasePass : public ge::fusion::DecomposePass {
public:
    explicit Conv3DBackpropFusionBasePass(const std::vector<ge::AscendString>& opTypes) : DecomposePass(opTypes) {}

protected:
    /**
     * 初始化成员变量
     */
    virtual void InitMember();

    /**
     * 检查SOC和Intrinsic支持
     */
    virtual bool CheckSocAndIntrinsic();

    /**
     * 获取需要检查dtype的输入索引列表
     * InputV2返回{1}（检查filter），FilterV2返回{0}（检查x）
     * @return 需要检查dtype的输入索引列表
     */
    virtual std::vector<int32_t> GetDtypeCheckInputIndices() const = 0;

    /**
     * 检查数据类型并保存Tensor描述（统一实现）
     */
    bool CheckDtypeAndSaveDescs(const ge::GNode& node);

    /**
     * 获取各输入的索引（InputV2和FilterV2不同）
     * @param inputIdx0 第一个输入索引（input_size或x）
     * @param inputIdx1 第二个输入索引（filter或filter_size）
     * @param outBackpropIdx out_backprop输入索引
     */
    virtual void GetInputIndex(int32_t& inputIdx0, int32_t& inputIdx1, int32_t& outBackpropIdx) const = 0;

    /**
     * 检查是否满足融合要求
     */
    bool MeetRequirements(const ge::GNode& convBpInputNode) override;

    /**
     * 获取节点属性
     */
    bool GetNodeAttrs(const ge::GNode& node);

    /**
     * 获取算子类型
     */
    virtual ge::AscendString GetNodeType() const = 0;

    /**
     * 检查是否需要Transpose
     */
    virtual bool CheckTransposeNeeded(const ge::GNode& node) = 0;

    /**
     * 替换逻辑
     */
    virtual ge::fusion::GraphUniqPtr Replacement(const ge::GNode& convBpInputNode) = 0;

protected:
    NpuArch npuArch = NpuArch::DAV_RESV;
    bool isDynamic = false;

    // Tensor描述
    ge::TensorDesc srcInSizeDesc;  // input_size (InputV2) 或 x (FilterV2)
    ge::TensorDesc srcFltDesc;     // filter (InputV2) 或 filter_size (FilterV2)
    ge::TensorDesc srcDedyDesc;    // out_backprop
    ge::TensorDesc srcOutDesc;     // output

    // Conv3DBackprop属性
    Conv3DBackpropFusionUtils::Conv3DBackpropAttrs conv3dBpInputAttr;
};

} // namespace ops

#endif // CONV3D_BACKPROP_FUSION_BASE_PASS_H