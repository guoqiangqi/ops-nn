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
//           + NCDHW（fmap/weight/output）+ groups==1 + cout>64 + cin>64
//           + 最小转置组装进半块 UB：c0 × AlignB(kh*kw, k0) × dtypeSize <= ubSize/2（c0 = max(k0, 16)：
//             16 通道转置组，8 位档整 c1=32 通道；对齐后每行 = m 个 32B DB，m 无上界）。
// kernel 侧门控：conv3d_v2_tilingkey.h 的 5HD SEL 同样只在 NCDHW fmap/weight/output 组合下生成 OPEN（5HD）
// 模板，其余场景仅 CLOSE。
// 5HD 使能与 UB 切分的约束常量（kernel 侧 conv3d_v2_weight_5hd_impl.h 有同名同口径常量）：
constexpr uint64_t WEIGHT_5HD_TRANS_CHN = 16;      // 5HD 转置通道粒度：TransDataTo5HD 按 16 通道分组
constexpr uint64_t WEIGHT_5HD_DB_BYTES = 32;            // DataBlock 32 字节：MTE 指令 stride 的计数单位
constexpr uint64_t WEIGHT_5HD_REPEAT_TIMES_MAX = 255;  // TransDataTo5HD repeatTimes 参数为 uint8
constexpr uint64_t WEIGHT_5HD_MIN_HW = 2;              // kh*kw >= 2 才使能：1*1 无空间聚合，5HD 转换无收益
constexpr uint64_t WEIGHT_5HD_MIN_CHANNEL = 64;        // orgCo/orgCi 下限：小通道规模下转换开销大于 AIC 收益
inline bool IsWeight5HDMode3D(NpuArch npuArch, uint64_t groups, ConvFormat weightFormat, ConvFormat outputFormat,
                              ConvDtype weightDtype, uint64_t kernelHxkernelW, uint64_t orgCi, uint64_t orgCo,
                              uint64_t ubSize)
{
    const uint64_t dtypeSize = DTYPE_SIZE_TAB.at(weightDtype);
    // k0 取标准表（fp16/bf16=16、fp32=8、int8/hif8/fp8=32，与 kernel 侧 C0_SIZE/sizeof(WeightT) 同口径）；
    // 5HD 转置统一按 16 通道分组（fp32 相邻 2 个 c1 拼一组），8 位档整 c1（32 通道）驻留，
    // 故最小转置组宽 c0 = max(k0, 16)
    const uint64_t k0 = static_cast<uint64_t>(
        CUBE_MKN_MAP.GetMKN(weightDtype, optiling::conv_ops_tiling::MKN_K_IDX));
    const uint64_t c0 = k0 > WEIGHT_5HD_TRANS_CHN ? k0 : WEIGHT_5HD_TRANS_CHN;
    const uint64_t alignHwByte = AlignB(kernelHxkernelW, k0) * dtypeSize;
    // repeatTimes = m（每行占的 DB 数）承担行内 DB 遍历，受指令 uint8 上限 255 约束，超限不使能
    return (npuArch == NpuArch::DAV_9201 || npuArch == NpuArch::DAV_9202) &&
           groups == 1 && weightFormat == ConvFormat::NCDHW && outputFormat == ConvFormat::NCDHW &&
           kernelHxkernelW >= WEIGHT_5HD_MIN_HW &&
           orgCo > WEIGHT_5HD_MIN_CHANNEL && orgCi > WEIGHT_5HD_MIN_CHANNEL &&
           c0 * alignHwByte <= ubSize / DOUBLE_BUFFER_NUM &&
           alignHwByte / WEIGHT_5HD_DB_BYTES <= WEIGHT_5HD_REPEAT_TIMES_MAX;
}

// Weight 5HD 模式的 UB 切分搜索（在 IsWeight5HDMode3D 命中后调用）：api tiling 与 repo tiling 复用同一实现，
// 保证两条通路行为一致。使能条件已保证最小转置组装可容纳（c0 × alignHwByte <= ubSize/DOUBLE_BUFFER_NUM），
// 搜索必命中，写入 bUbKStep/bUbNStep。
inline void CalcWeight5HDUbTiling(uint64_t kernelHxkernelW, uint64_t orgCi, uint64_t orgCo, uint64_t k0,
                                  uint64_t kBL1, ConvDtype weightDtype, uint64_t ubSize, uint32_t& bUbKStep,
                                  uint32_t& bUbNStep)
{
    // in 半区 tile = [coutSplit][cinSplit × kdSplit][hw]，字节 = coutSplit × cinSplit × kdSplit × alignHwByte <= halfUb。
    // K 方向分两种情况：case1 切 cin（kd=1）、case2 cin 完整切 kd；先缩 kd 再缩 cin。
    uint64_t alignHwByte = AlignB(kernelHxkernelW, k0) * DTYPE_SIZE_TAB.at(weightDtype);
    uint64_t halfUb = ubSize / DOUBLE_BUFFER_NUM;

    // 1) K 方向（cin×dk）倒着搜：UB tile 是 chunk 内的再细分。chunk 按 dk 切、cin 完整（kBL1 = dk_sub × AlignB(cin,k0) × hw），
    //    上界 = 完整 cin 通道 × chunk 的深度片数 dk_sub；要么切 cin（kd 逐片，kdSplit=1）要么切 kd（cin 完整，kdSplit>1）；尾块由 kernel 处理。
    // cinSplit 一律 16 对齐（16/32 位档 = k0 对齐不变；fp32 从 8 改 16——转置按 16 通道组，组内通道完整，
    // 尾组的越界补零通道属于超出 c1Total 的 c1，kernel 侧 CopyOut 按 curC1Cnt 截断不落 GM）。
    const uint64_t transdata5hdAlign = k0 > WEIGHT_5HD_TRANS_CHN ? k0 : WEIGHT_5HD_TRANS_CHN;
    uint64_t cinSplit = AlignB(orgCi, transdata5hdAlign);   // 完整 cin 通道数（16 对齐）
    // kdSplit 上界 = chunk 的深度片数 dk_sub = kBL1/(cinAlign×hw)——除数用 k0 对齐的 cinAlign
    //（kBL1Range 的整除口径；fp32 下若误用 16 对齐的 cinSplit，kBL1=cinAlign×hw 的整除项会除成 0 白白回退）
    uint64_t kdSplit = kBL1 / (AlignB(orgCi, k0) * kernelHxkernelW);
    // kBL1 < cinAlign×hw（L1 chunk 装不下整 cin 的单个 d 片）时 kdSplit=0——原代码下方除法除零
    // → SIGFPE（fp16_ci2048_kd4 / bi_ci2048_kd2 实测）。此时走 case1（子 d 片 chunk：chunk = 单 dk
    // 片内的连续 ci 段，kernel 侧 SetParams/ConvertChunk 双形态分解已支持）。
    if (kdSplit == 0) {
        kdSplit = 1;  // 单 dk 片起搜：靠 while 缩 cinSplit 把 UB pass 装进 chunk（chunk-fit 约束已有）
    }
    // chunk-fit 收缩：UB pass 覆盖（cinSplit×kdSplit×hw）不超过 16 对齐口径的 chunk——kBL1 按
    // WEIGHT_5HD_TRANS_CHN 向上对齐后再比（pass 是 16 的倍数，允许 pass 略超 kBL1 至对齐补零段：
    // 超出部分由 kernel 侧尾块收窄截断不转，由下一 chunk 的转换覆盖，不丢不错）。kdSplit 优先缩
    //（cin 保持完整），kd 到 1 再缩 cin；cinSplit 保底一个转置组宽（transdata5hdAlign 通道），触底
    // 即停（使能门控已保证单个转置组装得进半块 UB，下方除法无零风险）。
    while (cinSplit > transdata5hdAlign &&
           (cinSplit * kdSplit * alignHwByte > halfUb ||
            cinSplit * kdSplit * kernelHxkernelW > AlignB(kBL1, WEIGHT_5HD_TRANS_CHN))) {
        if (kdSplit > 1) {
            kdSplit--;  // case2：先缩 kd（cin 保持完整）
        } else {
            cinSplit -= transdata5hdAlign;  // case1：kd 已 1，缩 cin
        }
    }

    // 2) N 方向（cout）独立搜：每个 vec 核负责的 cout 数（bUbNStep），
    //    只受 UB 容量约束（cinSplit × kdSplit × coutSplit × alignHwByte <= halfUb），不依赖 singleCo/nDim。
    //    K 方向搜索已保证 cinSplit × kdSplit × alignHwByte <= halfUb，故 coutSplit >= 1。
    uint64_t coutSplit = halfUb / (cinSplit * kdSplit * alignHwByte);
    coutSplit = coutSplit > orgCo ? orgCo : coutSplit;

    // bUbKStep = cin_split × kd_split（不乘 kh*kw）：vec 每次搬入的处理量（一个 chunk 内的 UB 细分）
    bUbKStep = static_cast<uint32_t>(cinSplit * kdSplit);
    bUbNStep = static_cast<uint32_t>(coutSplit);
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
