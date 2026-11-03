/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_v2_tiling.h
 * \brief
 */

#ifndef CONV_OP_TILING_CONV3D_V2_TILING_H
#define CONV_OP_TILING_CONV3D_V2_TILING_H

#include <memory>
#include "../../../../common/op_host/op_tiling/arch35/conv_api_tiling_base.h"
#include "../../../../common/op_host/op_tiling/arch35/conv_api_tiling_algorithm_base.h"
#include "../../../../conv3d_v2/op_kernel/conv3d_v2_tiling_data.h"
#include "conv/common/op_host/op_tiling/arch35/conv_template_utils.h"
#include "conv/conv3d_v2/op_kernel/conv3d_v2_tiling_data.h"
#include "conv/common/op_host/op_tiling/arch35/conv_api_strategy.h"
namespace conv_tiling {
// Weight 5HD 模式判定（960，NCDHW weight）：
// AIV 把 NCDHW 转成 5HD 写 GM workspace，AIC 再 Nd2Nz 读回 L1。api/repo tiling 复用同一判定。
// 使能条件：960 芯片（npuArch 为 DAV_9201/DAV_9202）+ 非 1×1（无 kh*kw 上界，hw 的预算由 UB 条件承担）
//           + NCDHW + groups==1 + cout>64 + cin>64 + kBL1 fullload 或双缓冲
//           + 最小转置组装进半块 UB：c0 × AlignB(kh*kw×dtype, 32B) <= ubSize/2（c0 为 5HD 的 C0：
//             16/32 位档 =16 通道一组，8 位档 =32 通道一组；AlignB 后每行 = m 个 32B DB，m 无上界）。
// kernel 侧门控：conv3d_v2_tilingkey.h 的 CONV3D_WEIGHT_5HD_SEL 同样只在 __NPU_ARCH__ 9201/9202 展开。
inline bool IsWeight5HDMode3D(NpuArch npuArch, uint64_t groups, ConvFormat weightFormat, ConvDtype weightDtype,
                              uint64_t kernelHxkernelW, uint64_t orgCi, uint64_t orgCo,
                              uint64_t kBL1, uint64_t weightKSize, uint64_t pbBL1, uint64_t ubSize)
{
    const uint64_t dtypeSize = DTYPE_SIZE_TAB.at(weightDtype);
    const uint64_t c0 = (dtypeSize == 1U) ? 32U : 16U;   // 5HD C0：16/32 位=16，8 位=32
    const uint64_t alignHwByte = AlignB(kernelHxkernelW * dtypeSize, 32U);  // AlignB 到 32B（各 TU 可见的公共实现）
    return (npuArch == NpuArch::DAV_9201 || npuArch == NpuArch::DAV_9202) &&
           groups == 1 && weightFormat == ConvFormat::NCDHW &&
           kernelHxkernelW >= 2 &&
           orgCo > 64 && orgCi > 64 &&
           (kBL1 == weightKSize || pbBL1 == DOUBLE_BUFFER_NUM) &&
           c0 * alignHwByte <= ubSize / 2U;
}

// Weight 5HD 模式的 UB 切分搜索（在 IsWeight5HDMode3D 命中后调用）：api tiling 与 repo tiling 复用同一实现，
// 保证两条通路行为一致。命中返回 true 并写入 bUbKStep/bUbNStep；UB 连最小 K 切分都塞不下返回 false 并置 0（回退 Dn2Nz）。
inline bool CalcWeight5HDUbTiling(uint64_t kernelHxkernelW, uint64_t orgCi, uint64_t orgCo, uint64_t k0,
                                  uint64_t kBL1, ConvDtype weightDtype, uint64_t ubSize, uint32_t& bUbKStep,
                                  uint32_t& bUbNStep)
{
    bUbKStep = 0;
    bUbNStep = 0;
    // in 半区 tile = [coutSplit][effCinSplit × kdSplit][hw]（effCinSplit = 16 对齐后的 cinSplit，fp32 专用），
    // 字节 = coutSplit * effCinSplit * kdSplit * alignHwByte <= halfUb。
    // K 方向分两种情况：case1 切 cin（kd=1）、case2 cin 完整切 kd；先缩 kd 再缩 cin。
    uint64_t alignHwByte = AlignB(kernelHxkernelW * DTYPE_SIZE_TAB.at(weightDtype), 32);
    uint64_t halfUb = ubSize / 2;

    // 1) K 方向（cin×dk）倒着搜：UB tile 是 chunk 内的再细分。chunk 按 dk 切、cin 完整（kBL1 = dk_sub × AlignB(cin,k0) × hw），
    //    上界 = 完整 cin（AlignB(cin,k0) 通道）× chunk 的深度片数 dk_sub；要么切 cin（dk 逐片，kdSplit=1）要么切 kd（cin 完整，kdSplit>1）；尾块由 kernel 处理。
    uint64_t cinSplit = AlignB(orgCi, k0);                  // 完整 cin 通道数（对齐 k0）
    // cinSplit 递减步长 = LCM(k0, 16)：保证 tile 通道数同时为 16 的倍数（TransDataTo5HD 转置组完整）和 k0 的倍数（c1 完整）；
    // fp32 的尾组不足 2 c1 时由 kernel ZeroPadTail 补零凑满 16 行。
    const uint64_t cinSplitStep = k0 > 16 ? k0 : 16;
    // effCinSplit = ceil(cinSplit/16)*16（fp32：in 半区行步长按 16 对齐后计——尾组补零凑满 16 行也占 UB）；
    // fp16（k0=16）/int8（k0=32）下 cinSplit 本就是 16/32 倍数，恒等。预算按 effCinSplit 算防 in 半区溢出。
    const auto effCinSplit = [&cinSplit]() { return (cinSplit + 15U) / 16U * 16U; };
    uint64_t kdSplit = kBL1 / (cinSplit * kernelHxkernelW);        // chunk 的深度片数 dk_sub
    while (effCinSplit() * kdSplit * alignHwByte > halfUb) {
        if (kdSplit > 1) {
            kdSplit--;  // case2：先缩 kd（cin 保持完整）
        } else {
            cinSplit = cinSplit >= cinSplitStep ? cinSplit - cinSplitStep : 0;  // case1：kd 已 1，缩 cin
        }
        if (cinSplit == 0) {
            break;
        }
    }

    if (cinSplit == 0) {
        return false;
    }

    // 2) N 方向（cout）独立搜：每个 vec 核负责的 cout 数（bUbNStep），
    //    只受 UB 容量约束（effCinSplit × kdSplit × coutSplit × alignHwByte <= halfUb），不依赖 singleCo/nDim。
    //    K 方向搜索已保证 effCinSplit × kdSplit × alignHwByte <= halfUb，故 coutSplit >= 1。
    uint64_t coutSplit = halfUb / (effCinSplit() * kdSplit * alignHwByte);
    coutSplit = coutSplit > orgCo ? orgCo : coutSplit;

    // bUbKStep = cin_split × kd_split（不乘 kh*kw）：vec 每次搬入的处理量（一个 chunk 内的 UB 细分）
    bUbKStep = static_cast<uint32_t>(cinSplit * kdSplit);
    bUbNStep = static_cast<uint32_t>(coutSplit);
    return true;
}

class __attribute__((visibility("default"))) Conv3dTiling : public ConvTilingBase {
public:
    Conv3dTiling() {};
    explicit Conv3dTiling(const PlatformInfo& platform) : ConvTilingBase(platform) {};
    ~Conv3dTiling() override {};
    int64_t GetTiling(Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tiling);
    int64_t Compute() override;
    bool GetTiling(conv_tiling::BasicBlockInfo& basicBlockInfo, Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tiling,
                   std::shared_ptr<conv_tiling::ConvAPIStrategy> apiStrategy);
    int64_t GetTilingData(optiling::conv_ops_tiling::ConvAscendcAttrInfo convAttrInfo,
                          optiling::conv_ops_tiling::ConvAscendcDescInfo convDescInfo,
                          optiling::conv_ops_tiling::ConvAscendcTilingFlag flagInfo,
                          optiling::conv_ops_tiling::ConvAscendcShapesInfo convShapeInfo,
                          optiling::conv_ops_tiling::ConvOpsConstParams convOpsConstParams,
                          optiling::conv_ops_tiling::NumBlocksRes numBlocksRes,
                          Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tilingData);
    void SetShape(optiling::conv_ops_tiling::ConvAscendcTilingFlag flagInfo,
                  optiling::conv_ops_tiling::ConvAscendcShapesInfo convShapeInfo,
                  optiling::conv_ops_tiling::ConvOpsConstParams convOpsConstParams,
                  optiling::conv_ops_tiling::NumBlocksRes numBlocksRes);
    void SetOrgWeightShape(int64_t orgCo, int64_t orgKd, int64_t orgKh, int64_t orgKw);
    void SetOrgFmapShape(int64_t orgCi, int64_t orgDi, int64_t orgHi, int64_t orgWi);
    void SetSingleWeightShape(int64_t singleCi, int64_t singleKd, int64_t singleKh, int64_t singleKw);
    void SetSingleOutputShape(int64_t singleCo, int64_t singleDo, int64_t singleM, int64_t singleBatch);
    void SetSingleOutputShape(int64_t singleCo, int64_t singleDo, int64_t singleHo, int64_t singleWo,
                              int64_t singleBatch);
    void SetWeightType(TPosition pos, ConvFormat format, ConvDtype dtype);
    void SetFmapType(TPosition pos, ConvFormat format, ConvDtype dtype);
    void SetBiasType(TPosition pos, ConvFormat format, ConvDtype dtype);
    void SetOutputType(TPosition pos, ConvFormat format, ConvDtype dtype);
    void SetPadding(int64_t padHead, int64_t padTail, int64_t padTop, int64_t padBottom, int64_t padLeft,
                    int64_t padRight);
    void SetDilation(int64_t dilationH, int64_t dilationW, int64_t dilationD);
    void SetStride(int64_t strideH, int64_t strideW, int64_t strideD);
    void SetGroups(int32_t groups);
    void SetOptGroupParams(int32_t enlarge, int64_t singleGroups, int64_t singleGroupOpt);
    void CalcOptGroupParams(const optiling::conv_ops_tiling::ConvOriGroupInfo& oriGroupInfo,
                            optiling::conv_ops_tiling::ConvOptGroupInfo& optGroupInfo) const;
    void SetOutputOrder(int8_t outOrder);
    void SetScalarParams(Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tiling);
    void SetHF32(bool hf32EnableFlag, bool hf32TransModeFlag);
    void SetScaleType(TPosition pos, ConvFormat format, ConvDtype dtype);
    void SetQuantConvFlag(bool quantConvEnable);
    void SetFixpipeParams(const optiling::conv_ops_tiling::FixpipeInfo& fixpipeInfo);
    void SetOffsetx(int8_t offsetx);
    void SetRoundMode(int8_t roundMode);
    void InitFlag();
    void SetKernelSplit(bool isKernelSplitIn);
    bool CheckBBmodeLimits(BasicBlockInfo& basicBlockInfo) override;
    bool CheckShapeBBModePhase1() override;
    void Infer5hdShape() override;

private:
    std::shared_ptr<ConvTilingAlgorithmBase> algoPtr;
    void SetTilingData(Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tiling);
    void SetAttrsTilingData(Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tiling);
    void SetUnionDataXt(Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tiling);
    uint32_t CalcAL1SpaceSize(Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tiling);
    bool CheckInputParam();
    bool CheckShape() override;
    bool CheckFormat() override;
    bool CheckAlgorithmLimit() override;
    bool CheckAttr() override;
    bool CheckAttrBBModePhase1() override;
    bool CheckAttrBeforeCoreBind();
    bool CheckGroupsBBModePhase1();
    bool CheckDataCopyLimits();
    bool CheckFixpipeLimits();
    bool CheckInstructionLimits() override;
    bool CheckInputShape();
    bool CheckFeaMapShape();
    bool CheckWeightShape();
    bool CheckFmapShapeBeforeCoreBind();
    bool CheckWeightShapeBeforeCoreBind();
    bool CheckInputFormat();
    bool CheckSoc();
};
} // namespace conv_tiling

#endif
