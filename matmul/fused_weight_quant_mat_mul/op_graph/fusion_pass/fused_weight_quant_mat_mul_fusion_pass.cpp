/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You should obtain a copy of the License at
 *
 * http://www.hiascend.com/hiascend/cann_open_source
 */

/*!
 * \file fused_weight_quant_mat_mul_fusion_pass.cpp
 * \brief FusedWeightQuantMatMulFusionPass
 *
 * Fusion pattern（子模式 a，y FP16）: fuse WeightQuantBatchMatmulV2 + Relu into FusedWeightQuantMatMul.
 *
 *   x  weight  antiquant_scale [bias]
 *    \    |         |             /
 *     WeightQuantBatchMatmulV2 ──┘
 *               │
 *             Relu ──> (唯一 consumer)
 * ─────────────────────────────────>
 *   x  weight  antiquant_scale [bias]
 *    \    |         |             /
 *     FusedWeightQuantMatMul (fused_op_type="relu")
 *               │
 *          y (fp16)
 *
 * Fusion pattern（子模式 b，y INT8 输出量化，2026-10-09 增补）:
 * fuse WeightQuantBatchMatmulV2 + Relu + AscendQuant/AscendQuantV2。
 *
 *   x  weight  antiquant_scale(Const) [bias]
 *    \    |         |             /
 *     WeightQuantBatchMatmulV2(y fp16) ──┘
 *               │
 *             Relu ──> (唯一 consumer)
 *               │
 *           AscendQuant[V2](y int8) ── scale [offset]
 * ─────────────────────────────────>
 *   x  weight  antiquant_scale'(Const, 合并编码) [bias]
 *    \    |         |             /
 *     FusedWeightQuantMatMul (fused_op_type="relu")
 *               │
 *          y (int8)
 *
 * 输出量化由 pass 常量折叠承载（底座 wqbmm_v2 无独立 quant 输入通路，y=INT8 由
 * antiquant_scale 的 uint64 合并编码承载，见设计方案 §6.3）：
 *   combined[i] = encode(decode(antiquant_scale[i]) / s_q)
 *   decode/encode 对应 fixpipe deq scale 编码（fp32 位模式截断高 19 位，
 *   对齐 cmct/kernel_qbmm_cube.h 的 DEQ_SCALE_MUL）。乘法方向为 V0.5 上板定标项，
 *   若硬件为除法约定则折叠公式取倒数。
 *
 * 保守准入（图模式无 fallback，不满足任一条件放弃融合，Relu 保持独立节点）：
 *   1. 平台门槛：NpuArch == "5102"（1952）
 *   2. WQBMMV2：x FP16 / weight INT8 且 ND / y FP16（INT8 输出场景不融合——
 *      relu(quant(mm)) 与 quant(relu(mm)) 语义漂移）
 *   3. WQBMMV2 可选输入 antiquant_offset/quant_scale/quant_offset 均未接入
 *      （底座 mc62 checker 本就要求为空，pass 预判做双保险）
 *   4. antiquant_scale 为 UINT64 且 PerChannel（group_size == 0，shape (n)/(1,n)/(n,1)）
 *   5. bias 未接入或 dtype ∈ {FP16, INT32}
 *   6. Relu 是 WQBMMV2 输出的唯一 consumer
 *   7. 透传属性 transpose_x/transpose_weight/antiquant_group_size/dtype，忽略 inner_precise
 *      （融合算子固定高精度模式），fused_op_type 固定 "relu"（输出量化由 y dtype 承载）
 *   8. 子模式 b 追加（任一不满足 → fallback 子模式 a，AscendQuant 保持独立节点）：
 *      a) Relu 的唯一 consumer 为 AscendQuant/AscendQuantV2 且其输出 dtype 为 INT8；
 *      b) sqrt_mode 为 false、round_mode 为默认 round（其他舍入模式与 fixpipe REQ8
 *         舍入行为不一致，不融合）；
 *      c) 对称量化 only：offset 属性为 0（V1）/ offset 输入未接入或 Const 全零（V2）；
 *      d) AscendQuant(V1) scale 属性为正有限值；AscendQuantV2 scale 输入为 Const
 *         （FP32 或 UINT64 编码，shape (1,) per-tensor 或 (n,) per-channel）；
 *      e) WQBMMV2 的 antiquant_scale 为 Const（uint64 (n)）——折叠前提；
 *      f) 折叠结果有限（s_q > 0，无除零/溢出）
 */

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/es_graph_builder.h"
#include "ge/compliant_node_builder.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "platform/soc_spec.h"
#include "runtime/runtime/base.h"
#include "version/ge-compiler_version.h"
#include "matmul/common/op_graph/fusion_pass/weight_quant_fusion_utils.h"
#include "fused_weight_quant_mat_mul_fusion_pass.h"

namespace ops {
using ge::fusion::GraphUniqPtr;
using ge::fusion::SubgraphBoundary;
using ge::fusion::SubgraphInput;
using ge::fusion::SubgraphOutput;
using ge::fusion::SubgraphRewriter;
using weight_quant::GetInputNode;

static const char* kFusedOpType = "FusedWeightQuantMatMulFusionPass";
static const char* kOpTypeRelu = "Relu";
static const char* kOpTypeWqbmmV2 = "WeightQuantBatchMatmulV2";
static const char* kOpTypeAscendQuant = "AscendQuant";
static const char* kOpTypeAscendQuantV2 = "AscendQuantV2";
static const char* kOpTypeConst = "Const";
static const char* kFusedOpName = "FusedWeightQuantMatMul";

// AscendQuantV2 输入布局（对齐 es_nn es_AscendQuantV2 原型）：x(0)/scale(1)/offset(2)
// （与上方 WQBMMV2 的 quant_scale(4)/quant_offset(5) 输入端口区分命名）
constexpr int64_t kQuantNodeScalePort = 1;
constexpr int64_t kQuantNodeOffsetPort = 2;

static const std::string kNpuArch5102 = "5102";

// 输入索引与底座严格对齐：x=0, weight=1, antiquant_scale=2, antiquant_offset=3,
// quant_scale=4, quant_offset=5, bias=6
constexpr int64_t kXPort = 0;
constexpr int64_t kWeightPort = 1;
constexpr int64_t kAntiQuantScalePort = 2;
constexpr int64_t kAntiQuantOffsetPort = 3;
constexpr int64_t kQuantScalePort = 4;
constexpr int64_t kQuantOffsetPort = 5;
constexpr int64_t kBiasPort = 6;

// 平台门槛：仅 1952（NpuArch 5102）。
// 优先读 fe::PlatformInfoManager（图编译上下文已加载，且 UT 可 mock），失败时回退 rtGetSocSpec。
static bool CheckPlatform()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) ==
        ge::SUCCESS) {
        if (platformInfo.soc_info.arch_type != static_cast<int32_t>(NpuArch::DAV_RESV)) {
            OP_LOGD(kFusedOpType, "The fusion pass is not supported on arch [%d]", platformInfo.soc_info.arch_type);
            return false;
        }
        return true;
    }
    constexpr uint32_t kMaxLen = 32;
    char npuArchStr[kMaxLen] = {};
    if (rtGetSocSpec("version", "NpuArch", npuArchStr, kMaxLen) == 0) {
        std::string npuArch(npuArchStr);
        if (npuArch != kNpuArch5102) {
            OP_LOGD(kFusedOpType, "The fusion pass is not supported on NpuArch [%s]", npuArch.c_str());
            return false;
        }
        return true;
    }
    OP_LOGW(kFusedOpType, "Failed to get platform info, skip fusion pass");
    return false;
}

static bool GetNodeInputDesc(const ge::GNode& node, int64_t port, ge::TensorDesc& desc)
{
    return node.GetInputDesc(port, desc) == ge::GRAPH_SUCCESS;
}

// 可选输入未接入判定：无上游数据节点即视为未接入
static bool IsOptionalInputAbsent(const ge::GNode& node, int64_t port)
{
    auto peer = node.GetInDataNodesAndPortIndexs(port);
    return peer.first == nullptr;
}

struct FusedCtx {
    ge::GNodePtr nodeWqbmm;
    ge::GNodePtr nodeRelu;
    bool transX = false;
    bool transWeight = false;
    int64_t groupSize = 0;
    int64_t dtype = -1;
    // 子模式 b（y INT8 输出量化）：Relu 后接的量化节点与折叠结果；nodeQuant 为空即子模式 a
    ge::GNodePtr nodeQuant;
    int64_t nDim = 0;
    std::vector<uint64_t> foldedScale;
};

static bool CheckWqbmmDtype(const ge::GNode& node)
{
    ge::TensorDesc xDesc;
    ge::TensorDesc wDesc;
    ge::TensorDesc scaleDesc;
    ge::TensorDesc yDesc;
    if (!GetNodeInputDesc(node, kXPort, xDesc) || !GetNodeInputDesc(node, kWeightPort, wDesc) ||
        !GetNodeInputDesc(node, kAntiQuantScalePort, scaleDesc)) {
        OP_LOGD(kFusedOpType, "Failed to get input desc of WQBMMV2 node");
        return false;
    }
    if (node.GetOutputDesc(0, yDesc) != ge::GRAPH_SUCCESS) {
        OP_LOGD(kFusedOpType, "Failed to get output desc of WQBMMV2 node");
        return false;
    }
    if (xDesc.GetDataType() != ge::DT_FLOAT16) {
        OP_LOGD(kFusedOpType, "The dtype of x is %d, must be float16", static_cast<int32_t>(xDesc.GetDataType()));
        return false;
    }
    if (wDesc.GetDataType() != ge::DT_INT8) {
        OP_LOGD(kFusedOpType, "The dtype of weight is %d, must be int8",
                static_cast<int32_t>(wDesc.GetDataType()));
        return false;
    }
    if (scaleDesc.GetDataType() != ge::DT_UINT64) {
        OP_LOGD(kFusedOpType, "The dtype of antiquant_scale is %d, must be uint64",
                static_cast<int32_t>(scaleDesc.GetDataType()));
        return false;
    }
    if (yDesc.GetDataType() != ge::DT_FLOAT16) {
        OP_LOGD(kFusedOpType, "The dtype of y is %d, must be float16 (int8 output is not fused)",
                static_cast<int32_t>(yDesc.GetDataType()));
        return false;
    }
    auto wFormat = wDesc.GetFormat();
    if (wFormat != ge::FORMAT_ND && wFormat != ge::FORMAT_NCHW) {
        OP_LOGD(kFusedOpType, "The format of weight is %d, must be ND", static_cast<int32_t>(wFormat));
        return false;
    }
    return true;
}

// antiquant_scale PerChannel 校验：group_size == 0 且 scale shape 为 (n)/(1,n)/(n,1)
static bool CheckAntiQuantScale(const ge::GNode& node, bool transWeight, int64_t& nDim)
{
    int64_t groupSize = 0;
    if (node.GetAttr(ge::AscendString("antiquant_group_size"), groupSize) != ge::GRAPH_SUCCESS) {
        OP_LOGD(kFusedOpType, "Failed to get attr antiquant_group_size of WQBMMV2");
        return false;
    }
    if (groupSize != 0) {
        OP_LOGD(kFusedOpType, "antiquant_group_size is %ld, only per-channel (0) is fused", groupSize);
        return false;
    }
    ge::TensorDesc wDesc;
    if (!GetNodeInputDesc(node, kWeightPort, wDesc)) {
        return false;
    }
    auto wShape = wDesc.GetOriginShape().GetDims();
    if (wShape.size() < 2) {
        OP_LOGD(kFusedOpType, "The dim num of weight is %zu, must be >= 2", wShape.size());
        return false;
    }
    nDim = transWeight ? wShape[wShape.size() - 2] : wShape[wShape.size() - 1];
    ge::TensorDesc scaleDesc;
    if (!GetNodeInputDesc(node, kAntiQuantScalePort, scaleDesc)) {
        return false;
    }
    auto scaleShape = scaleDesc.GetOriginShape().GetDims();
    int64_t scaleSize = 1;
    for (auto dim : scaleShape) {
        scaleSize *= dim;
    }
    // per-channel：shape (n) / (1,n) / (n,1) / (n,1)与(1,n)均满足 size == n；
    // scaleSize == 1 为 per-tensor（一期不融合）；size != n 为 per-group 或非常规 shape（不融合）
    if (nDim > 0 && scaleSize != nDim) {
        OP_LOGD(kFusedOpType, "antiquant_scale size is %ld, must be per-channel with size n[%ld]", scaleSize, nDim);
        return false;
    }
    return true;
}

// ===== 子模式 b（y INT8 输出量化）：常量折叠辅助 =====

// fixpipe deq scale 编码：fp32 位模式截断高 19 位（低 13 位尾数清零，低 32 位存放），
// 对齐 cmct/kernel_qbmm_cube.h:40,193 的 DEQ_SCALE_MUL 处理（"fixpipe只能取高19位"）
constexpr uint32_t kDeqScaleMask = 0xFFFFE000U;

static float DecodeDeqScale(uint64_t encoded)
{
    // 截断值仍是合法 fp32（低尾数位为零），按位解释即无损解码
    uint32_t bits = static_cast<uint32_t>(encoded & 0xFFFFFFFFU);
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint64_t EncodeDeqScale(float value)
{
    uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint64_t>(bits & kDeqScaleMask);
}

// 读取 Const 节点的 value tensor（对齐 anti_quant_matmul_fusion_pass 的 GetConstValue 前置条件）
static bool GetConstTensor(const ge::GNodePtr& node, ge::Tensor& tensor)
{
    if (node == nullptr) {
        return false;
    }
    ge::AscendString type;
    if (node->GetType(type) != ge::GRAPH_SUCCESS || std::string(type.GetString()) != kOpTypeConst) {
        return false;
    }
    if (node->GetAttr(ge::AscendString("value"), tensor) != ge::GRAPH_SUCCESS) {
        OP_LOGD(kFusedOpType, "Failed to get const value attr");
        return false;
    }
    return tensor.GetData() != nullptr;
}

// 读取 WQBMMV2 的 antiquant_scale Const 数据（uint64，size == n）
static bool ReadAntiQuantScaleConst(const ge::GNode& wqbmmNode, int64_t nDim, std::vector<uint64_t>& data)
{
    auto peer = wqbmmNode.GetInDataNodesAndPortIndexs(kAntiQuantScalePort);
    ge::Tensor tensor;
    if (!GetConstTensor(peer.first, tensor)) {
        OP_LOGD(kFusedOpType, "antiquant_scale is not a Const node, skip quant fusion");
        return false;
    }
    if (tensor.GetTensorDesc().GetDataType() != ge::DT_UINT64) {
        OP_LOGD(kFusedOpType, "antiquant_scale const dtype is not uint64, skip quant fusion");
        return false;
    }
    if (tensor.GetSize() < sizeof(uint64_t) * static_cast<size_t>(nDim)) {
        OP_LOGD(kFusedOpType, "antiquant_scale const size %zu less than n[%ld]", tensor.GetSize(), nDim);
        return false;
    }
    const uint64_t* ptr = reinterpret_cast<const uint64_t*>(tensor.GetData());
    data.assign(ptr, ptr + static_cast<size_t>(nDim));
    return true;
}

// 量化节点数值语义校验：sqrt_mode 关闭 + round_mode 为默认 round（V1/V2 同名属性）
static bool CheckQuantSemantics(const ge::GNode& node)
{
    bool sqrtMode = false;
    (void)node.GetAttr(ge::AscendString("sqrt_mode"), sqrtMode); // 缺省 false
    if (sqrtMode) {
        OP_LOGD(kFusedOpType, "sqrt_mode is true, skip quant fusion");
        return false;
    }
    ge::AscendString roundMode;
    if (node.GetAttr(ge::AscendString("round_mode"), roundMode) == ge::GRAPH_SUCCESS) {
        std::string mode(roundMode.GetString());
        std::transform(mode.begin(), mode.end(), mode.begin(), ::tolower);
        if (!mode.empty() && mode != "round") {
            OP_LOGD(kFusedOpType, "round_mode is [%s], only default round is fused", roundMode.GetString());
            return false;
        }
    }
    return true;
}

// 读取 Const 的全量 fp32 数值（DT_FLOAT 直读 / DT_UINT64 按 deq scale 编码解码）
static bool ReadConstFloats(const ge::GNodePtr& node, std::vector<float>& values)
{
    ge::Tensor tensor;
    if (!GetConstTensor(node, tensor)) {
        return false;
    }
    auto dtype = tensor.GetTensorDesc().GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_UINT64) {
        OP_LOGD(kFusedOpType, "const dtype %d is not float/uint64", static_cast<int32_t>(dtype));
        return false;
    }
    size_t elemSize = (dtype == ge::DT_UINT64) ? sizeof(uint64_t) : sizeof(float);
    if (tensor.GetSize() == 0UL || tensor.GetSize() % elemSize != 0UL) {
        OP_LOGD(kFusedOpType, "const tensor size %zu is not aligned to elem size %zu", tensor.GetSize(), elemSize);
        return false;
    }
    size_t elemNum = tensor.GetSize() / elemSize;
    if (dtype == ge::DT_FLOAT) {
        const float* ptr = reinterpret_cast<const float*>(tensor.GetData());
        values.assign(ptr, ptr + elemNum);
    } else {
        const uint64_t* ptr = reinterpret_cast<const uint64_t*>(tensor.GetData());
        values.resize(elemNum);
        for (size_t i = 0; i < elemNum; i++) {
            values[i] = DecodeDeqScale(ptr[i]);
        }
    }
    return true;
}

// 折叠：combined[i] = s_w[i] / s_q[i]（per-tensor s_q 广播）。
// VREQ8 的乘法方向为 V0.5 上板定标项，若硬件为除法约定此处取倒数即可
static bool FoldQuantScale(const std::vector<uint64_t>& antiScale, const std::vector<float>& quantScale,
                           std::vector<uint64_t>& folded)
{
    folded.assign(antiScale.size(), 0UL);
    for (size_t i = 0; i < antiScale.size(); i++) {
        float sW = DecodeDeqScale(antiScale[i]);
        float sQ = quantScale[i < quantScale.size() ? i : 0UL];
        if (!std::isfinite(sW) || !std::isfinite(sQ) || sQ <= 0.0F) {
            OP_LOGD(kFusedOpType, "invalid scale value (sW=%f, sQ=%f), skip quant fusion", sW, sQ);
            return false;
        }
        float combined = sW / sQ;
        if (!std::isfinite(combined)) {
            OP_LOGD(kFusedOpType, "folded scale is not finite, skip quant fusion");
            return false;
        }
        folded[i] = EncodeDeqScale(combined);
    }
    return true;
}

// 子模式 b 匹配：Relu 唯一 consumer 为 AscendQuant/AscendQuantV2 且输出 INT8 时做常量折叠。
// 任一条件不满足返回 false（调用方 fallback 子模式 a）
static bool MatchQuantFusion(FusedCtx& ctx)
{
    auto consumers = ctx.nodeRelu->GetOutDataNodesAndPortIndexs(0);
    if (consumers.size() != 1 || consumers.front().first == nullptr) {
        return false;
    }
    ge::GNodePtr quantNode = consumers.front().first;
    ge::AscendString type;
    if (quantNode->GetType(type) != ge::GRAPH_SUCCESS) {
        return false;
    }
    std::string typeStr(type.GetString());
    if (typeStr != kOpTypeAscendQuant && typeStr != kOpTypeAscendQuantV2) {
        return false;
    }
    ge::TensorDesc quantOutDesc;
    if (quantNode->GetOutputDesc(0, quantOutDesc) != ge::GRAPH_SUCCESS ||
        quantOutDesc.GetDataType() != ge::DT_INT8) {
        OP_LOGD(kFusedOpType, "The output dtype of quant node is not int8, skip quant fusion");
        return false;
    }
    if (!CheckQuantSemantics(*quantNode)) {
        return false;
    }
    std::vector<float> quantScale;
    if (typeStr == kOpTypeAscendQuant) {
        // V1：scale/offset 为标量属性
        float scale = 0.0F;
        float offset = 0.0F;
        if (quantNode->GetAttr(ge::AscendString("scale"), scale) != ge::GRAPH_SUCCESS) {
            OP_LOGD(kFusedOpType, "Failed to get scale attr of AscendQuant, skip quant fusion");
            return false;
        }
        (void)quantNode->GetAttr(ge::AscendString("offset"), offset); // 缺省 0
        if (offset != 0.0F) {
            OP_LOGD(kFusedOpType, "offset attr is %f (asymmetric quant), skip quant fusion", offset);
            return false;
        }
        quantScale = {scale};
    } else {
        // V2：scale 为输入（须 Const，FP32/UINT64 编码，(1,) per-tensor 或 (n,) per-channel）
        auto scalePeer = quantNode->GetInDataNodesAndPortIndexs(kQuantNodeScalePort);
        if (!ReadConstFloats(scalePeer.first, quantScale)) {
            OP_LOGD(kFusedOpType, "quant scale is not a readable Const, skip quant fusion");
            return false;
        }
        if (quantScale.empty() || (quantScale.size() != 1UL &&
                                   static_cast<int64_t>(quantScale.size()) != ctx.nDim)) {
            OP_LOGD(kFusedOpType, "quant scale size %zu is neither 1 nor n[%ld]", quantScale.size(), ctx.nDim);
            return false;
        }
        // offset：未接入或 Const 全零（对称量化 only；全零 offset 任意 shape 均为对称语义）
        auto offsetPeer = quantNode->GetInDataNodesAndPortIndexs(kQuantNodeOffsetPort);
        if (offsetPeer.first != nullptr) {
            std::vector<float> offsetValues;
            if (!ReadConstFloats(offsetPeer.first, offsetValues)) {
                OP_LOGD(kFusedOpType, "quant offset is not a readable Const, skip quant fusion");
                return false;
            }
            for (auto v : offsetValues) {
                if (v != 0.0F) {
                    OP_LOGD(kFusedOpType, "quant offset is nonzero (asymmetric quant), skip quant fusion");
                    return false;
                }
            }
        }
    }
    // antiquant_scale 须为 Const（uint64 (n)），折叠为合并编码
    std::vector<uint64_t> antiScale;
    if (!ReadAntiQuantScaleConst(*ctx.nodeWqbmm, ctx.nDim, antiScale)) {
        return false;
    }
    if (!FoldQuantScale(antiScale, quantScale, ctx.foldedScale)) {
        return false;
    }
    ctx.nodeQuant = quantNode;
    return true;
}

static bool MatchAndValidate(const ge::GNode& wqbmmNode, FusedCtx& ctx)
{
    ctx.nodeWqbmm = std::make_shared<ge::GNode>(wqbmmNode);
    // Relu 须为 WQBMMV2 输出的唯一 consumer
    auto consumers = ctx.nodeWqbmm->GetOutDataNodesAndPortIndexs(0);
    if (consumers.size() != 1 || consumers.front().first == nullptr) {
        OP_LOGD(kFusedOpType, "The output of WQBMMV2 has no consumer or more than one consumer");
        return false;
    }
    ge::GNodePtr nextNode = consumers.front().first;
    ge::AscendString nextType;
    if (nextNode->GetType(nextType) != ge::GRAPH_SUCCESS) {
        return false;
    }
    if (std::string(nextType.GetString()) != kOpTypeRelu) {
        OP_LOGD(kFusedOpType, "The only consumer of WQBMMV2 is [%s], not Relu", nextType.GetString());
        return false;
    }
    ctx.nodeRelu = nextNode;

    if (!CheckWqbmmDtype(*ctx.nodeWqbmm)) {
        return false;
    }
    // 可选输入：antiquant_offset/quant_scale/quant_offset 必须未接入
    if (!IsOptionalInputAbsent(*ctx.nodeWqbmm, kAntiQuantOffsetPort) ||
        !IsOptionalInputAbsent(*ctx.nodeWqbmm, kQuantScalePort) ||
        !IsOptionalInputAbsent(*ctx.nodeWqbmm, kQuantOffsetPort)) {
        OP_LOGD(kFusedOpType, "antiquant_offset/quant_scale/quant_offset must be absent for fusion");
        return false;
    }
    // bias：未接入或 FP16/INT32
    auto biasPeer = ctx.nodeWqbmm->GetInDataNodesAndPortIndexs(kBiasPort);
    if (biasPeer.first != nullptr) {
        ge::TensorDesc biasDesc;
        if (!GetNodeInputDesc(*ctx.nodeWqbmm, kBiasPort, biasDesc)) {
            return false;
        }
        auto biasDtype = biasDesc.GetDataType();
        if (biasDtype != ge::DT_FLOAT16 && biasDtype != ge::DT_INT32) {
            OP_LOGD(kFusedOpType, "The dtype of bias is %d, must be float16/int32", static_cast<int32_t>(biasDtype));
            return false;
        }
    }
    // 透传属性
    if (ctx.nodeWqbmm->GetAttr(ge::AscendString("transpose_x"), ctx.transX) != ge::GRAPH_SUCCESS ||
        ctx.nodeWqbmm->GetAttr(ge::AscendString("transpose_weight"), ctx.transWeight) != ge::GRAPH_SUCCESS ||
        ctx.nodeWqbmm->GetAttr(ge::AscendString("antiquant_group_size"), ctx.groupSize) != ge::GRAPH_SUCCESS) {
        OP_LOGD(kFusedOpType, "Failed to get transpose/group attrs of WQBMMV2");
        return false;
    }
    ctx.dtype = -1;
    (void)ctx.nodeWqbmm->GetAttr(ge::AscendString("dtype"), ctx.dtype); // dtype 属性缺省 -1
    if (!CheckAntiQuantScale(*ctx.nodeWqbmm, ctx.transWeight, ctx.nDim)) {
        return false;
    }
    return true;
}

static void SetTensorDesc(ge::TensorDesc& desc, const ge::DataType& dtype, const ge::Shape& shape,
                          const ge::Format& format)
{
    desc.SetDataType(dtype);
    desc.SetShape(shape);
    desc.SetFormat(format);
    desc.SetOriginShape(shape);
    desc.SetOriginFormat(format);
}

static void SetProducerOutputDesc(ge::GNode* producer, const ge::DataType& dtype, const ge::Shape& shape,
                                  const ge::Format& format)
{
    if (producer == nullptr) {
        return;
    }
    ge::TensorDesc desc;
    producer->GetOutputDesc(0, desc);
    SetTensorDesc(desc, dtype, shape, format);
    producer->UpdateOutputDesc(0, desc);
}

static void SetConsumerInputDesc(ge::GNode* consumer, int64_t port, const ge::DataType& dtype, const ge::Shape& shape,
                                 const ge::Format& format)
{
    if (consumer == nullptr) {
        return;
    }
    ge::TensorDesc desc;
    consumer->GetInputDesc(port, desc);
    SetTensorDesc(desc, dtype, shape, format);
    consumer->UpdateInputDesc(port, desc);
}

// 构建替换子图：FusedWeightQuantMatMul 节点（无 es 生成接口，走 CompliantNodeBuilder 通用建点）
// 子模式 a：antiquant_scale 取子图输入（外部边直连）；子模式 b：折叠为内部 Const（合并编码），
// 输出 desc 取量化节点输出（INT8）
static GraphUniqPtr BuildReplacementGraph(const FusedCtx& ctx)
{
    ge::TensorDesc xDesc;
    if (ctx.nodeWqbmm->GetInputDesc(kXPort, xDesc) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    ge::TensorDesc wDesc;
    if (ctx.nodeWqbmm->GetInputDesc(kWeightPort, wDesc) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    ge::TensorDesc scaleDesc;
    if (ctx.nodeWqbmm->GetInputDesc(kAntiQuantScalePort, scaleDesc) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    ge::TensorDesc outDesc;
    if (ctx.nodeQuant != nullptr) {
        // 子模式 b：融合输出与量化节点输出一致（relu/量化均不改 shape，dtype 为 INT8）
        if (ctx.nodeQuant->GetOutputDesc(0, outDesc) != ge::GRAPH_SUCCESS) {
            return nullptr;
        }
    } else if (ctx.nodeRelu->GetOutputDesc(0, outDesc) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }

    auto builder = ge::es::EsGraphBuilder("replacement");
    auto rX = builder.CreateInput(0, "x", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());
    auto rW = builder.CreateInput(1, "weight", wDesc.GetDataType(), wDesc.GetFormat(), wDesc.GetShape().GetDims());
    // 子模式 a：scale 为子图输入（索引 2）；子模式 b：折叠结果建内部 Const（边界不含 scale）
    ge::es::EsTensorHolder rScale(nullptr);
    int64_t biasInputIdx = 3;
    if (ctx.nodeQuant != nullptr) {
        rScale = builder.CreateConst(ctx.foldedScale, {ctx.nDim}, ge::DT_UINT64, ge::FORMAT_ND);
        biasInputIdx = 2;
    } else {
        rScale = builder.CreateInput(2, "antiquant_scale", scaleDesc.GetDataType(), scaleDesc.GetFormat(),
                                     scaleDesc.GetShape().GetDims());
    }
    ge::es::EsTensorHolder rBias(nullptr);
    auto biasPeer = ctx.nodeWqbmm->GetInDataNodesAndPortIndexs(kBiasPort);
    bool hasBias = biasPeer.first != nullptr;
    if (hasBias) {
        ge::TensorDesc biasDesc;
        if (ctx.nodeWqbmm->GetInputDesc(kBiasPort, biasDesc) != ge::GRAPH_SUCCESS) {
            return nullptr;
        }
        rBias = builder.CreateInput(biasInputIdx, "bias", biasDesc.GetDataType(), biasDesc.GetFormat(),
                                    biasDesc.GetShape().GetDims());
    }

    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    if (graph == nullptr) {
        return nullptr;
    }
    ge::GNode fusedNode = ge::es::CompliantNodeBuilder(graph)
                              .OpType(kFusedOpName)
                              .Name(kFusedOpName)
                              .IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                            {"weight", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                            {"antiquant_scale", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                            {"antiquant_offset", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                            {"quant_scale", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                            {"quant_offset", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                            {"bias", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""}})
                              .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                              .Build();
    if (ge::es::AddEdgeAndUpdatePeerDesc(*graph, *rX.GetProducer(), rX.GetProducerOutIndex(), fusedNode, kXPort) !=
        ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    if (ge::es::AddEdgeAndUpdatePeerDesc(*graph, *rW.GetProducer(), rW.GetProducerOutIndex(), fusedNode,
                                         kWeightPort) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    if (ge::es::AddEdgeAndUpdatePeerDesc(*graph, *rScale.GetProducer(), rScale.GetProducerOutIndex(), fusedNode,
                                         kAntiQuantScalePort) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    if (hasBias && ge::es::AddEdgeAndUpdatePeerDesc(*graph, *rBias.GetProducer(), rBias.GetProducerOutIndex(),
                                                    fusedNode, kBiasPort) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    // 属性：透传 transpose_x/transpose_weight/antiquant_group_size/dtype（忽略 inner_precise，
    // 融合算子固定高精度模式），fused_op_type 固定 relu（输出量化由 y dtype 承载）
    bool transX = ctx.transX;
    bool transWeight = ctx.transWeight;
    int64_t groupSize = ctx.groupSize;
    int64_t dtype = ctx.dtype;
    ge::AscendString fusedOpType("relu");
    if (fusedNode.SetAttr(ge::AscendString("transpose_x"), transX) != ge::GRAPH_SUCCESS ||
        fusedNode.SetAttr(ge::AscendString("transpose_weight"), transWeight) != ge::GRAPH_SUCCESS ||
        fusedNode.SetAttr(ge::AscendString("antiquant_group_size"), groupSize) != ge::GRAPH_SUCCESS ||
        fusedNode.SetAttr(ge::AscendString("dtype"), dtype) != ge::GRAPH_SUCCESS ||
        fusedNode.SetAttr(ge::AscendString("fused_op_type"), fusedOpType) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }

    SetProducerOutputDesc(rX.GetProducer(), xDesc.GetDataType(), xDesc.GetShape(), xDesc.GetFormat());
    SetProducerOutputDesc(rW.GetProducer(), wDesc.GetDataType(), wDesc.GetShape(), wDesc.GetFormat());
    if (ctx.nodeQuant != nullptr) {
        SetProducerOutputDesc(rScale.GetProducer(), ge::DT_UINT64, ge::Shape({ctx.nDim}), ge::FORMAT_ND);
    } else {
        SetProducerOutputDesc(rScale.GetProducer(), scaleDesc.GetDataType(), scaleDesc.GetShape(),
                              scaleDesc.GetFormat());
    }
    if (hasBias) {
        ge::TensorDesc biasDesc;
        if (ctx.nodeWqbmm->GetInputDesc(kBiasPort, biasDesc) != ge::GRAPH_SUCCESS) {
            return nullptr;
        }
        SetProducerOutputDesc(rBias.GetProducer(), biasDesc.GetDataType(), biasDesc.GetShape(), biasDesc.GetFormat());
    }
    SetProducerOutputDesc(&fusedNode, outDesc.GetDataType(), outDesc.GetShape(), outDesc.GetFormat());
    SetConsumerInputDesc(&fusedNode, kXPort, xDesc.GetDataType(), xDesc.GetShape(), xDesc.GetFormat());
    SetConsumerInputDesc(&fusedNode, kWeightPort, wDesc.GetDataType(), wDesc.GetShape(), wDesc.GetFormat());
    if (ctx.nodeQuant != nullptr) {
        SetConsumerInputDesc(&fusedNode, kAntiQuantScalePort, ge::DT_UINT64, ge::Shape({ctx.nDim}), ge::FORMAT_ND);
    } else {
        SetConsumerInputDesc(&fusedNode, kAntiQuantScalePort, scaleDesc.GetDataType(), scaleDesc.GetShape(),
                             scaleDesc.GetFormat());
    }
    if (hasBias) {
        ge::TensorDesc biasDesc;
        if (ctx.nodeWqbmm->GetInputDesc(kBiasPort, biasDesc) != ge::GRAPH_SUCCESS) {
            return nullptr;
        }
        SetConsumerInputDesc(&fusedNode, kBiasPort, biasDesc.GetDataType(), biasDesc.GetShape(),
                             biasDesc.GetFormat());
    }

    auto yOut = ge::es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(fusedNode, 0));
    return builder.BuildAndReset({yOut});
}

static std::unique_ptr<SubgraphBoundary> BuildBoundary(const FusedCtx& ctx)
{
    auto boundary = std::make_unique<SubgraphBoundary>();

    ge::fusion::SubgraphInput input0;
    input0.AddInput({*ctx.nodeWqbmm, kXPort});
    if (boundary->AddInput(0, std::move(input0)) != ge::SUCCESS) {
        return nullptr;
    }
    ge::fusion::SubgraphInput input1;
    input1.AddInput({*ctx.nodeWqbmm, kWeightPort});
    if (boundary->AddInput(1, std::move(input1)) != ge::SUCCESS) {
        return nullptr;
    }
    if (ctx.nodeQuant == nullptr) {
        // 子模式 a：antiquant_scale 外部边直连为子图输入
        ge::fusion::SubgraphInput input2;
        input2.AddInput({*ctx.nodeWqbmm, kAntiQuantScalePort});
        if (boundary->AddInput(2, std::move(input2)) != ge::SUCCESS) {
            return nullptr;
        }
    }
    // 子模式 b：antiquant_scale 由内部 Const（合并编码）承载，不进边界
    auto biasPeer = ctx.nodeWqbmm->GetInDataNodesAndPortIndexs(kBiasPort);
    if (biasPeer.first != nullptr) {
        int64_t biasIdx = (ctx.nodeQuant != nullptr) ? 2 : 3;
        ge::fusion::SubgraphInput inputBias;
        inputBias.AddInput({*ctx.nodeWqbmm, kBiasPort});
        if (boundary->AddInput(biasIdx, std::move(inputBias)) != ge::SUCCESS) {
            return nullptr;
        }
    }
    // 融合输出边界：子模式 a 取 Relu 输出（fp16），子模式 b 取量化节点输出（int8）
    if (ctx.nodeQuant != nullptr) {
        ge::fusion::SubgraphOutput output({*ctx.nodeQuant, 0});
        if (boundary->AddOutput(0, std::move(output)) != ge::SUCCESS) {
            return nullptr;
        }
    } else {
        ge::fusion::SubgraphOutput output({*ctx.nodeRelu, 0});
        if (boundary->AddOutput(0, std::move(output)) != ge::SUCCESS) {
            return nullptr;
        }
    }
    return boundary;
}

static ge::Status ProcessSingleNodeFusion(const ge::GraphPtr& graph, const ge::GNode& wqbmmNode,
                                          ge::CustomPassContext& passContext)
{
    FusedCtx ctx;
    if (!MatchAndValidate(wqbmmNode, ctx)) {
        return ge::GRAPH_NOT_CHANGED;
    }
    // 子模式 b 尝试（y INT8 输出量化）：条件不满足时 fallback 子模式 a（nodeQuant 保持空）
    (void)MatchQuantFusion(ctx);
    auto replacement = BuildReplacementGraph(ctx);
    if (replacement == nullptr) {
        OP_LOGW(kFusedOpType, "Failed to build replacement graph");
        return ge::GRAPH_NOT_CHANGED;
    }
    auto boundary = BuildBoundary(ctx);
    if (boundary == nullptr) {
        OP_LOGW(kFusedOpType, "Failed to build boundary");
        return ge::GRAPH_NOT_CHANGED;
    }

    passContext.SetPassName(ge::AscendString(kFusedOpType));
#if GE_COMPILER_VERSION_NUM >= 90100000
    // GE 9.1.0+ 运行时存在带 CustomPassContext 的 Replace 强符号，优先使用（对齐
    // anti_quant_matmul_fusion_pass 的版本兼容写法）
    using ReplaceWithCtxFn = ge::Status (*)(const ge::fusion::SubgraphBoundary&, const ge::Graph&,
                                            ge::CustomPassContext&);
    auto replaceWithCtx = static_cast<ReplaceWithCtxFn>(&ge::fusion::SubgraphRewriter::Replace);
    if (replaceWithCtx != nullptr) {
        if (replaceWithCtx(*boundary, *replacement, passContext) != ge::SUCCESS) {
            OP_LOGW(kFusedOpType, "SubgraphRewriter::Replace failed");
            return ge::GRAPH_NOT_CHANGED;
        }
    } else if (ge::fusion::SubgraphRewriter::Replace(*boundary, *replacement) != ge::SUCCESS) {
        OP_LOGW(kFusedOpType, "SubgraphRewriter::Replace failed");
        return ge::GRAPH_NOT_CHANGED;
    }
#else
    if (ge::fusion::SubgraphRewriter::Replace(*boundary, *replacement) != ge::SUCCESS) {
        OP_LOGW(kFusedOpType, "SubgraphRewriter::Replace failed");
        return ge::GRAPH_NOT_CHANGED;
    }
#endif

    // 移除旧节点：子模式 a 移除 Relu 与 WQBMMV2；子模式 b 另移除量化节点
    // （Replace 成功后各节点输出均已被替换；旧 antiquant_scale Const 在 b 模式下成为孤立
    // 节点，由 GE 图清理回收，可能仍被其他节点共享引用，不做显式删除）
    if (ctx.nodeQuant != nullptr && graph->RemoveNode(*ctx.nodeQuant) != ge::GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to remove quant node after fusion");
    }
    if (graph->RemoveNode(*ctx.nodeRelu) != ge::GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to remove Relu node after fusion");
    }
    if (graph->RemoveNode(*ctx.nodeWqbmm) != ge::GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to remove WQBMMV2 node after fusion");
    }
    if (ctx.nodeQuant != nullptr) {
        OP_LOGI(kFusedOpType,
                "Fuse WeightQuantBatchMatmulV2 + Relu + AscendQuant into FusedWeightQuantMatMul(y int8) succeeded");
    } else {
        OP_LOGI(kFusedOpType, "Fuse WeightQuantBatchMatmulV2 + Relu into FusedWeightQuantMatMul succeeded");
    }
    return ge::SUCCESS;
}

ge::Status FusedWeightQuantMatMulFusionPass::Run(ge::GraphPtr& graph, ge::CustomPassContext& passContext)
{
    if (!CheckPlatform()) {
        return ge::GRAPH_NOT_CHANGED;
    }
    if (graph == nullptr || !graph->IsValid()) {
        OP_LOGW(kFusedOpType, "Graph is null or invalid, skip fusion pass.");
        return ge::GRAPH_NOT_CHANGED;
    }
    OP_LOGD(kFusedOpType, "Enter FusedWeightQuantMatMulFusionPass");

    std::vector<ge::GNode> wqbmmNodes;
    for (auto& node : graph->GetDirectNode()) {
        ge::AscendString opType;
        if (node.GetType(opType) != ge::GRAPH_SUCCESS) {
            continue;
        }
        if (std::string(opType.GetString()) != kOpTypeWqbmmV2) {
            continue;
        }
        wqbmmNodes.emplace_back(node);
    }
    if (wqbmmNodes.empty()) {
        OP_LOGD(kFusedOpType, "No matched WeightQuantBatchMatmulV2 node found, exit fusion pass");
        return ge::GRAPH_NOT_CHANGED;
    }
    bool changed = false;
    for (auto& node : wqbmmNodes) {
        auto status = ProcessSingleNodeFusion(graph, node, passContext);
        if (status == ge::SUCCESS) {
            changed = true;
            continue;
        }
        if (status != ge::GRAPH_NOT_CHANGED) {
            return status;
        }
    }
    OP_LOGD(kFusedOpType, "FusedWeightQuantMatMulFusionPass completed");
    return changed ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED;
}

#if GE_COMPILER_VERSION_NUM >= 90100000
REG_FUSION_PASS(FusedWeightQuantMatMulFusionPass)
    .Stage(weight_quant::IsGeVersionSupported() ? ge::CustomPassStage::kCompatibleInherited :
                                                  ge::CustomPassStage::kAfterInferShape);
#endif

} // namespace ops
