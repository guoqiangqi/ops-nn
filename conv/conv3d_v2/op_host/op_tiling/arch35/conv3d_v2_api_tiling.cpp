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
 * \file conv3d_v2_tiling.cpp
 * \brief
 */
#include <set>
#include <utility>
#include <cstdint>
#include <unordered_set>
#include <unordered_map>
#include "common/op_host/op_tiling/arch35/conv_api_tiling_algorithm_HWmode.h"
#include "common/op_host/op_tiling/arch35/conv_api_tiling_algorithm_Mmode.h"
#include "common/op_host/op_tiling/arch35/conv_api_tiling_algorithm_BBmode.h"
#include "conv3d_v2_tiling.h"
#include "conv3d_v2_api_tiling.h"
#include "conv3d_v2/op_kernel/conv3d_v2_tiling_data.h"
#include "../conv3d_api_tiling_utils.h"
#include "conv/common/op_host/op_tiling/arch35/conv_base.h"

using namespace conv_tiling_algo_m;
using namespace conv_tiling_algo_hw;
using namespace conv_tiling_algo_bb;
using namespace std;

using optiling::conv_ops_tiling::ConvAlignB;
using optiling::conv_ops_tiling::ConvCeilDiv;

namespace conv_tiling {
namespace {
constexpr int64_t RET_FAIL = -1;

// 5HD 使能与 UB 切分的约束常量（kernel 侧 conv3d_v2_weight_5hd_impl.h 有同名同口径常量）
constexpr uint64_t WEIGHT_5HD_TRANS_CHN = 16;      // 5HD 转置通道粒度：TransDataTo5HD 按 16 通道分组
constexpr uint64_t WEIGHT_5HD_DB_BYTES = 32;            // DataBlock 32 字节：MTE 指令 stride 的计数单位
constexpr uint64_t WEIGHT_5HD_REPEAT_TIMES_MAX = 255;  // TransDataTo5HD repeatTimes 参数为 uint8
constexpr uint64_t WEIGHT_5HD_MIN_HW = 2;              // kh*kw >= 2 才使能：1*1 无空间聚合，5HD 转换无收益
constexpr uint64_t WEIGHT_5HD_MIN_CHANNEL = 64;        // orgCo/orgCi 下限：小通道规模下转换开销大于 AIC 收益
} // namespace

// Weight 5HD 模式判定（960，NCDHW weight/output）：
// AIV 把 NCDHW 转成 5HD 写 GM workspace，AIC 再 Nd2Nz 读回 L1。api/repo tiling 复用同一判定。
// 使能条件：960 芯片（npuArch 为 DAV_9201/DAV_9202）+ 非 1×1（无 kh*kw 上界，hw 的预算由 UB 条件承担）
//           + NCDHW（fmap/weight/output）+ groups==1 + cout>64 + cin>64
//           + 最小转置组装进半块 UB：c0 × AlignB(kh*kw, k0) × dtypeSize <= ubSize/2（c0 = max(k0, 16)：
//             16 通道转置组，8 位档整 c1=32 通道；对齐后每行 = m 个 32B DB，m 无上界）。
// kernel 侧门控：conv3d_v2_tilingkey.h 的 5HD SEL 同样只在 NCDHW fmap/weight/output 组合下生成 OPEN（5HD）
// 模板，其余场景仅 CLOSE。
bool IsWeight5HDMode3D(NpuArch npuArch, uint64_t groups, ConvFormat weightFormat, ConvFormat outputFormat,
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
    // repeatTimes = m（每行占的 DB 数）承担行内 DB 遍历，受指令 uint8 上限 255 约束，超限不使能。
    // fp8 weight 不使能（quant_conv3d 的 fp8 组合复用本 kernel；fp8 的 5HD 转换通路未验证，与 conv2d_v2 同款拦截）
    return (npuArch == NpuArch::DAV_9201 || npuArch == NpuArch::DAV_9202) &&
           groups == 1 && weightFormat == ConvFormat::NCDHW && outputFormat == ConvFormat::NCDHW &&
           weightDtype != ConvDtype::FLOAT8_E4M3FN &&
           kernelHxkernelW >= WEIGHT_5HD_MIN_HW &&
           orgCo > WEIGHT_5HD_MIN_CHANNEL && orgCi > WEIGHT_5HD_MIN_CHANNEL &&
           c0 * alignHwByte <= ubSize / DOUBLE_BUFFER_NUM &&
           alignHwByte / WEIGHT_5HD_DB_BYTES <= WEIGHT_5HD_REPEAT_TIMES_MAX;
}

// Weight 5HD 模式的 UB 切分搜索（在 IsWeight5HDMode3D 命中后调用）：api tiling 与 repo tiling 复用同一实现，
// 保证两条通路行为一致。使能条件已保证最小转置组装可容纳（c0 × alignHwByte <= ubSize/DOUBLE_BUFFER_NUM），
// 搜索必命中，写入 bUbKStep/bUbNStep。
void CalcWeight5HDUbTiling(uint64_t kernelHxkernelW, uint64_t orgCi, uint64_t orgCo, uint64_t k0,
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

void Conv3dTiling::InitFlag()
{
    this->isScaleBiasInUb = descInfo.fMapType.format == ConvFormat::NCDHW &&
                            descInfo.outputType.format == ConvFormat::NDHWC &&
                            descInfo.scaleType.dtype == ConvDtype::FLOAT32;
    // conv3d int8: scale and bias will be stored in UB but not in L1
    if (this->isScaleBiasInUb) {
        this->hasBias = false;
        this->hasScale = false;
    }
}

int64_t Conv3dTiling::GetTiling(Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tiling)
{
    if (!CheckInputParam()) {
        OP_LOGE(nodeType, "conv3d api tiling check params failed.");
        return RET_FAIL;
    }
    InitFlag();
    InferCubeInfo();
    Infer5hdShape();

    platformInfo.abL1mte2BandWidthCof = GetBandWidthCof();
    int64_t ret = Compute();
    if (ret == RET_FAIL) {
        OP_LOGE(nodeType, "conv3d api tiling compute failed.");
        return RET_FAIL;
    }
    ret = CheckTilingRes();
    if (ret == RET_FAIL) {
        OP_LOGE(nodeType, "conv3d api tiling check tiling result failed.");
        return RET_FAIL;
    }
    SetTilingData(tiling);
    return ret;
}

void Conv3dTiling::SetOutputOrder(int8_t outOrder) { this->outputOrder = outOrder; }

void Conv3dTiling::SetKernelSplit(bool isKernelSplitIn) { this->isKernelSplit = isKernelSplitIn; }

int64_t Conv3dTiling::Compute()
{
    switch (outputOrder) {
        case static_cast<int8_t>(OutputOrder::M):
            algoPtr = std::make_shared<ConvTilingAlgorithmMmode>(this);
            break;
        case static_cast<int8_t>(OutputOrder::HW):
            algoPtr = std::make_shared<ConvTilingAlgorithmHWmode>(this);
            break;
        default:
            OP_LOGE(nodeType, "Unsupported output order %d, only support Mmode(%d) and HWmode(%d).", outputOrder,
                    static_cast<int>(OutputOrder::M), static_cast<int>(OutputOrder::HW));
            return RET_FAIL;
    }
    int64_t ret = algoPtr->Process();
    return ret;
}

void Conv3dTiling::Infer5hdShape()
{
    this->shapeInfo.singleCi1 = CeilDiv(this->shapeInfo.singleCi, this->cubeInfo.k0);
    this->shapeInfo.singleCo1 = CeilDiv(this->shapeInfo.singleCo, this->cubeInfo.n0);
    if (outputOrder == static_cast<int8_t>(OutputOrder::M)) {
        this->shapeInfo.singleM1 = CeilDiv(this->shapeInfo.singleM, this->cubeInfo.m0);
    }
}

bool Conv3dTiling::CheckInputFormat()
{
    std::set<std::pair<ConvFormat, ConvFormat>> conv3dSupportFormatSet;
    if (platformInfo.npuArch == NpuArch::DAV_9201 || platformInfo.npuArch == NpuArch::DAV_9202) {
        conv3dSupportFormatSet = {{ConvFormat::NCDHW, ConvFormat::NCDHW},
                                  {ConvFormat::NCDHW, ConvFormat::NDHWC},
                                  {ConvFormat::NDHWC, ConvFormat::DHWCN},
                                  {ConvFormat::NCDHW, ConvFormat::FRACTAL_Z_3D}};
    } else {
        conv3dSupportFormatSet = {{ConvFormat::NCDHW, ConvFormat::NCDHW},
                                  {ConvFormat::NDHWC, ConvFormat::DHWCN},
                                  {ConvFormat::NCDHW, ConvFormat::FRACTAL_Z_3D},
                                  {ConvFormat::NCDHW, ConvFormat::DHWCN}};
    }

    // (NCDHW, DHWCN) 组合的 group conv(OptGroup 搬运路径)尚未支持, 先明确拒绝
    if (attrInfo.groups != 1 && descInfo.fMapType.format == ConvFormat::NCDHW &&
        descInfo.weightType.format == ConvFormat::DHWCN) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeType, "groups", std::to_string(attrInfo.groups),
                                              "fmap NCDHW + weight DHWCN does not support group conv yet");
        return false;
    }

    if (conv3dSupportFormatSet.find({descInfo.fMapType.format, descInfo.weightType.format}) ==
        conv3dSupportFormatSet.end()) {
        OP_LOGE(nodeType, "unSupported format combo: fmap format: %s, weight format: %s.",
                FORMAT_TO_STR.at(descInfo.fMapType.format).c_str(),
                FORMAT_TO_STR.at(descInfo.weightType.format).c_str());
        return false;
    }

    return true;
}

uint32_t Conv3dTiling::CalcAL1SpaceSize(Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tiling)
{
    uint64_t aL1SpaceSize = 0;
    uint64_t fmapSize = DTYPE_SIZE_TAB.at(descInfo.fMapType.dtype);
    uint64_t tmpKh = isKernelSplit ? tiling.khL1 : tiling.kernelH;
    uint64_t tmpKw = isKernelSplit ? tiling.kwL1 : tiling.kernelW;
    uint64_t dilatedKernelH = (tmpKh - 1) * tiling.dilationH + 1;
    if (outputOrder == static_cast<int8_t>(OutputOrder::M)) {
        uint64_t mL1Max = tiling.hoL1 < tiling.singleCoreHo ? tiling.hoL1 : tiling.singleCoreHo;
        uint64_t hoL1Max = std::min(mL1Max / tiling.orgWo + CONST_VALUE_2, tiling.orgHo);
        uint64_t hiAL1Max = (hoL1Max - 1) * tiling.strideH + dilatedKernelH;
        hiAL1Max = hiAL1Max > tiling.orgHi ? tiling.orgHi : hiAL1Max;

        aL1SpaceSize = tiling.cinAInCore * hiAL1Max * tiling.orgWi;
    } else {
        uint64_t hiAL1Max = (tiling.hoL1 - 1) * tiling.strideH + dilatedKernelH;
        hiAL1Max = hiAL1Max > tiling.orgHi ? tiling.orgHi : hiAL1Max;

        uint64_t wiAL1Max = 0;
        if (isC04Flag && tiling.singleCoreWo == tiling.woL1) {
            wiAL1Max = tiling.orgWi;

            aL1SpaceSize = AlignB(hiAL1Max * wiAL1Max, C0_SIZE / (fmapSize * C04_CIN_SIZE)) * C04_CIN_SIZE;
        } else {
            uint64_t dilatedKernelW = (tmpKw - 1) * tiling.dilationW + 1;
            wiAL1Max = (tiling.woL1 - 1) * tiling.strideW + dilatedKernelW;
            wiAL1Max = wiAL1Max > tiling.orgWi ? tiling.orgWi : wiAL1Max;

            aL1SpaceSize = tiling.cinAInCore * hiAL1Max * wiAL1Max;
        }
    }
    aL1SpaceSize = AlignB(aL1SpaceSize * fmapSize, C0_SIZE);

    return static_cast<uint32_t>(aL1SpaceSize);
}

void Conv3dTiling::SetScalarParams(Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tiling)
{
    // calculate the follow params in tiling process, for scalar optimization in kernel
    uint32_t kernelHxkernelW = tiling.kernelH * tiling.kernelW;
    uint32_t kernelValueInKSize = isKernelSplit ? tiling.khL1 * tiling.kwL1 : kernelHxkernelW;
    uint32_t cinAInCore = tiling.kAL1 / kernelValueInKSize;
    uint64_t kAL1Tail = (static_cast<uint64_t>(AlignB(tiling.singleCoreCi, cubeInfo.k0)) * tiling.kernelD *
                         kernelValueInKSize) %
                        tiling.kAL1;
    kAL1Tail = kAL1Tail == 0 ? tiling.kAL1 : kAL1Tail;
    uint64_t kBL1Tail = (static_cast<uint64_t>(tiling.singleCoreCi) * kernelValueInKSize) % tiling.kBL1;
    kBL1Tail = kBL1Tail == 0 ? tiling.kBL1 : kBL1Tail;
    uint32_t cinATailInCore = kAL1Tail / kernelValueInKSize;
    uint32_t cinBTailInCore = kBL1Tail / kernelValueInKSize;
    uint64_t orgHixWi = tiling.orgHi * tiling.orgWi;
    uint32_t cinOffsetBlockInGM = tiling.kAL1 / kernelValueInKSize * orgHixWi;
    uint32_t mStep = 0;
    if (outputOrder == static_cast<int8_t>(OutputOrder::M)) {
        mStep = AlignB(tiling.hoL0, cubeInfo.m0);
    } else {
        mStep = AlignB(tiling.hoL0 * tiling.woL0, cubeInfo.m0);
    }
    uint32_t fmapKStride = mStep / cubeInfo.m0;
    uint32_t nStep = CeilDiv(tiling.nL0, cubeInfo.n0);
    uint32_t kStep = tiling.kL0 / cubeInfo.k0;
    uint32_t weightKStride = CeilDiv(tiling.nBL1, cubeInfo.n0);
    uint32_t coutOffsetBlock = (tiling.orgCi / tiling.groups) * kernelHxkernelW;
    uint32_t cinBInCore = tiling.kBL1 / kernelValueInKSize;
    uint32_t nL1DivBlockSize = tiling.nBL1 / cubeInfo.n0;

    tiling.kernelHxkernelW = kernelHxkernelW;
    // kh*kw*kd has been guaranteed <= UINT32_MAX by the guard in CheckWeightShape, the uint32
    // tiling field below does not overflow.
    tiling.kernelHxkernelWxkernelD = static_cast<uint32_t>(static_cast<uint64_t>(tiling.kernelD) *
                                                           tiling.kernelHxkernelW);
    // l0TilingInfo.nL0 != 0 is checked before
    tiling.multiNBL1 = static_cast<uint32_t>(CeilDiv(tiling.nBL1, tiling.nL0));
    tiling.cinAInCore = cinAInCore;
    tiling.cinATailInCore = cinATailInCore;
    tiling.orgHixWi = orgHixWi;
    tiling.cinOffsetBlockInGM = cinOffsetBlockInGM;
    tiling.mStep = mStep;
    tiling.fmapKStride = fmapKStride;
    tiling.nStep = nStep;
    tiling.kStep = kStep;
    tiling.weightKStride = weightKStride;
    tiling.coutOffsetBlock = coutOffsetBlock;
    tiling.cinBInCore = cinBInCore;
    tiling.cinBTailInCore = cinBTailInCore;
    tiling.nL1DivBlockSize = nL1DivBlockSize;
    tiling.aL1SpaceSize = CalcAL1SpaceSize(tiling);
}

void Conv3dTiling::SetAttrsTilingData(Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tiling)
{
    tiling.strideH = static_cast<uint32_t>(this->attrInfo.strideH);
    tiling.strideW = static_cast<uint32_t>(this->attrInfo.strideW);
    tiling.strideD = static_cast<uint32_t>(this->attrInfo.strideD);
    tiling.dilationH = static_cast<uint32_t>(this->attrInfo.dilationH);
    tiling.dilationW = static_cast<uint32_t>(this->attrInfo.dilationW);
    tiling.dilationD = static_cast<uint32_t>(this->attrInfo.dilationD);
    tiling.padHead = static_cast<uint32_t>(this->attrInfo.padHead);
    tiling.padTail = static_cast<uint32_t>(this->attrInfo.padTail);
    tiling.padTop = static_cast<uint32_t>(this->attrInfo.padTop);
    tiling.padBottom = static_cast<uint32_t>(this->attrInfo.padBottom);
    tiling.padLeft = static_cast<uint32_t>(this->attrInfo.padLeft);
    tiling.padRight = static_cast<uint32_t>(this->attrInfo.padRight);

    tiling.groups = static_cast<uint32_t>(this->attrInfo.groups);

    if (this->optGroupFlag) {
        tiling.singleCoreGroups = static_cast<uint32_t>(shapeInfo.singleGroups);
        tiling.singleCoreGroupOpt = static_cast<uint32_t>(shapeInfo.singleGroupOpt);
        tiling.enlarge = static_cast<uint32_t>(shapeInfo.enlarge);
    }

    tiling.offsetx = this->attrInfo.offsetx;
    tiling.roundMode = this->attrInfo.roundMode;
    if (this->isScaleBiasInUb) {
        tiling.hasBias = 1;
        tiling.hasScale = 1;
    } else {
        tiling.hasBias = static_cast<uint8_t>(this->hasBias);
        tiling.hasScale = static_cast<uint8_t>(this->hasScale);
    }
}

void Conv3dTiling::SetUnionDataXt(Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tiling)
{
    conv_tiling::UnionDataXt unionDataXt;
    uint64_t tmpKh = isKernelSplit ? static_cast<uint64_t>(l1TilingInfo.khL1) : static_cast<uint64_t>(shapeInfo.orgkH);
    uint64_t tmpKw = isKernelSplit ? static_cast<uint64_t>(l1TilingInfo.kwL1) : static_cast<uint64_t>(shapeInfo.orgkW);
    unionDataXt.bf.kernelW = tmpKw;
    unionDataXt.bf.kernelW_highest_bit = (tmpKw & 0x100) >> 8; // 8 kernelW lower 8 bit
    unionDataXt.bf.kernelH = tmpKh;
    unionDataXt.bf.kernelH_highest_bit = (tmpKh & 0x100) >> 8; // 8 kernelH lower 8 bit
    unionDataXt.bf.dilationH = static_cast<uint32_t>(this->attrInfo.dilationH);
    unionDataXt.bf.dilationW = static_cast<uint32_t>(this->attrInfo.dilationW);
    unionDataXt.bf.strideH = static_cast<uint32_t>(this->attrInfo.strideH);
    unionDataXt.bf.strideW = static_cast<uint32_t>(this->attrInfo.strideW);
    tiling.unionDataXt = unionDataXt.n;
}

// Weight 5HD 模式判定（api tiling 成员包装，读基类成员；free 版供 repo tiling 复用）
void Conv3dTiling::SetTilingData(Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tiling)
{
    if (outputOrder == static_cast<int8_t>(OutputOrder::M)) {
        tiling.singleCoreHo = static_cast<uint64_t>(shapeInfo.singleM);
        tiling.hoL1 = static_cast<uint32_t>(l1TilingInfo.mAL1);
        tiling.hoL0 = static_cast<uint32_t>(l0TilingInfo.mL0);
    } else {
        tiling.singleCoreHo = static_cast<uint64_t>(shapeInfo.singleHo);
        tiling.singleCoreWo = static_cast<uint64_t>(shapeInfo.singleWo);
        tiling.hoL1 = static_cast<uint32_t>(l1TilingInfo.hoAL1);
        tiling.woL1 = static_cast<uint32_t>(l1TilingInfo.woAL1);
        tiling.hoL0 = static_cast<uint32_t>(l0TilingInfo.hoL0);
        tiling.woL0 = static_cast<uint32_t>(l0TilingInfo.woL0);
    }
    tiling.mUB = static_cast<uint32_t>(ubTilingInfo.mUb);
    tiling.nUB = static_cast<uint32_t>(ubTilingInfo.nUb);
    tiling.orgDo = static_cast<uint64_t>(this->shapeInfo.orgDo);
    tiling.orgHo = static_cast<uint64_t>(this->shapeInfo.orgHo);
    tiling.orgWo = static_cast<uint64_t>(this->shapeInfo.orgWo);
    tiling.orgDi = static_cast<uint64_t>(this->shapeInfo.orgDi);
    tiling.orgHi = static_cast<uint64_t>(this->shapeInfo.orgHi);
    tiling.orgWi = static_cast<uint64_t>(this->shapeInfo.orgWi);
    tiling.singleCoreBatch = static_cast<uint64_t>(this->shapeInfo.singleBatch);
    tiling.singleCoreDo = static_cast<uint64_t>(this->shapeInfo.singleDo);
    tiling.singleCoreCi = static_cast<uint32_t>(shapeInfo.singleCi);
    tiling.singleCoreCo = static_cast<uint32_t>(this->shapeInfo.singleCo);
    tiling.orgCo = static_cast<uint32_t>(this->shapeInfo.orgCo);
    tiling.orgCi = static_cast<uint32_t>(this->shapeInfo.orgCi);
    tiling.kernelD = static_cast<uint32_t>(this->shapeInfo.orgkD);
    tiling.kernelH = static_cast<uint32_t>(this->shapeInfo.orgkH);
    tiling.kernelW = static_cast<uint32_t>(this->shapeInfo.orgkW);

    SetAttrsTilingData(tiling);
    SetUnionDataXt(tiling);

    tiling.kAL1 = static_cast<uint32_t>(this->l1TilingInfo.kAL1);
    tiling.kBL1 = static_cast<uint32_t>(this->l1TilingInfo.kBL1);
    tiling.nBL1 = static_cast<uint32_t>(this->l1TilingInfo.nBL1);
    tiling.kL0 = static_cast<uint32_t>(this->l0TilingInfo.kL0);
    tiling.nL0 = static_cast<uint32_t>(this->l0TilingInfo.nL0);
    tiling.khL1 = static_cast<uint32_t>(this->l1TilingInfo.khL1);
    tiling.kwL1 = static_cast<uint32_t>(this->l1TilingInfo.kwL1);
    tiling.pBufferFlag = static_cast<uint32_t>(this->dbValue.pBufferFlag);

    tiling.iterateMNOrder = static_cast<uint8_t>(this->l1TilingInfo.iterateMNOrder);
    tiling.biasFullLoadFlag = static_cast<uint8_t>(this->l1TilingInfo.biasFullLoadFlag);
    tiling.fixpParamsFullLoadFlag = static_cast<uint8_t>(this->l1TilingInfo.fixpParamsFullLoadFlag);
    tiling.hf32Enable = static_cast<uint8_t>(this->hf32Enable);
    tiling.hf32TransMode = static_cast<uint8_t>(this->hf32TransMode);
    tiling.outputOrder = static_cast<uint8_t>(this->outputOrder);

    // Weight 5HD 模式（NCDHW weight，不限 outputOrder，M/HW 模式均可路由）：host 侧路由，命中时写入
    // bUbKStep/bUbNStep（真实 UB 切分尺寸）；未命中保持 tiling 结构体默认 0，回退 Dn2Nz 路径。
    // bUbKStep/bUbNStep 由 tilingkey 的 GetWeightUbTransVal 反推 WeightUbTrans=OPEN。
    //（判定/搜索与 repo 路径共用 free 函数，保证两条通路行为一致）
    const uint64_t kernelHxkernelW = static_cast<uint64_t>(shapeInfo.orgkH) * shapeInfo.orgkW;
    const bool isWeight5HD = conv_tiling::IsWeight5HDMode3D(
        platformInfo.npuArch, static_cast<uint64_t>(attrInfo.groups), descInfo.weightType.format,
        descInfo.outputType.format, descInfo.weightType.dtype, kernelHxkernelW, shapeInfo.orgCi, shapeInfo.orgCo,
        platformInfo.ubSize);
    if (isWeight5HD) {
        // kBL1 不覆盖：kBL1 是 L1 tiling 的 chunk 粒度（CV 同步一次 = cout × kBL1），
        // 与 UB 的 bUbKStep 独立；一个 chunk 内按 bUbKStep 分多个 UB tile。
        conv_tiling::CalcWeight5HDUbTiling(kernelHxkernelW, shapeInfo.orgCi, shapeInfo.orgCo, cubeInfo.k0,
                                           l1TilingInfo.kBL1, descInfo.weightType.dtype, platformInfo.ubSize,
                                           tiling.bUbKStep, tiling.bUbNStep);
    }

    SetScalarParams(tiling);
}

bool Conv3dTiling::CheckFeaMapShape()
{
    if (outputOrder == static_cast<int8_t>(OutputOrder::HW) && (shapeInfo.singleHo <= 0 || shapeInfo.singleWo <= 0)) {
        OP_LOGE(nodeType, "Input illegal singleHo: %ld, singleWo: %ld, which must > 0.", shapeInfo.singleHo,
                shapeInfo.singleWo);
        return false;
    }
    if (outputOrder == static_cast<int8_t>(OutputOrder::M) && shapeInfo.singleM <= 0) {
        OP_LOGE(nodeType, "Input illegal singleM: %ld, which must > 0.", shapeInfo.singleM);
        return false;
    }
    if (shapeInfo.singleDo <= 0) {
        OP_LOGE(nodeType, "Input illegal singleDo: %ld, which must > 0.", shapeInfo.singleDo);
        return false;
    }
    return CheckFmapShapeBeforeCoreBind();
}

bool Conv3dTiling::CheckFmapShapeBeforeCoreBind()
{
    if (shapeInfo.orgHi <= 0 || shapeInfo.orgWi <= 0 || shapeInfo.orgDi <= 0) {
        OP_LOGE(nodeType, "Input illegal orgHi: %ld, orgWi: %ld, orgDi: %ld, which must > 0.", shapeInfo.orgHi,
                shapeInfo.orgWi, shapeInfo.orgDi);
        return false;
    }
    if (shapeInfo.orgCi <= 0 || static_cast<uint64_t>(shapeInfo.orgCi) > MAX_31_BIT_NUM) {
        OP_LOGE(nodeType, "Input illegal orgCi: %ld, which must in range [1, %lu].", shapeInfo.orgCi, MAX_31_BIT_NUM);
        return false;
    }
    int64_t ciPerg = this->optGroupFlag ? shapeInfo.singleCi / shapeInfo.enlarge : shapeInfo.singleCi;
    if (ciPerg * attrInfo.groups != shapeInfo.orgCi) {
        OP_LOGE(nodeType, "only support groups * singleCi = orgCi, current groups: %d, singleCi: %ld, orgCi: %ld",
                attrInfo.groups, ciPerg, shapeInfo.orgCi);
        return false;
    }
    if (attrInfo.strideH == 0 || attrInfo.strideW == 0 || attrInfo.strideD == 0) {
        OP_LOGE(nodeType, "div zero when calculating output shape, strideH: %d, strideW: %d, strideD: %d",
                attrInfo.strideH, attrInfo.strideW, attrInfo.strideD);
        return false;
    }

    shapeInfo.orgHo = (shapeInfo.orgHi + attrInfo.padTop + attrInfo.padBottom -
                       attrInfo.dilationH * (shapeInfo.orgkH - 1) - 1) /
                          attrInfo.strideH +
                      1;
    shapeInfo.orgWo = (shapeInfo.orgWi + attrInfo.padLeft + attrInfo.padRight -
                       attrInfo.dilationW * (shapeInfo.orgkW - 1) - 1) /
                          attrInfo.strideW +
                      1;
    shapeInfo.orgDo = (shapeInfo.orgDi + attrInfo.padHead + attrInfo.padTail -
                       attrInfo.dilationD * (shapeInfo.orgkD - 1) - 1) /
                          attrInfo.strideD +
                      1;
    if (shapeInfo.orgHo <= 0 || shapeInfo.orgWo <= 0 || shapeInfo.orgDo <= 0) {
        OP_LOGE(nodeType, "Calculated output orgHo: %ld, orgWo: %ld, orgDo: %ld, which must > 0", shapeInfo.orgHo,
                shapeInfo.orgWo, shapeInfo.orgDo);
        return false;
    }
    return true;
}

bool Conv3dTiling::CheckWeightShape()
{
    if (shapeInfo.orgkH <= 0 || static_cast<uint64_t>(shapeInfo.orgkH) > MAX_31_BIT_NUM) {
        OP_LOGE(nodeType, "Input illegal kH: %ld, which must in range [1, %lu].", shapeInfo.orgkH, MAX_31_BIT_NUM);
        return false;
    }
    if (shapeInfo.orgkW <= 0 || static_cast<uint64_t>(shapeInfo.orgkW) > MAX_31_BIT_NUM) {
        OP_LOGE(nodeType, "Input illegal kW: %ld, which must in range [1, %lu].", shapeInfo.orgkW, MAX_31_BIT_NUM);
        return false;
    }
    if (shapeInfo.orgkD <= 0 || static_cast<uint64_t>(shapeInfo.orgkD) > MAX_31_BIT_NUM) {
        OP_LOGE(nodeType, "Input illegal kD: %ld, which must in range [1, %lu].", shapeInfo.orgkD, MAX_31_BIT_NUM);
        return false;
    }
    if (shapeInfo.orgCo <= 0 || static_cast<uint64_t>(shapeInfo.orgCo) > MAX_31_BIT_NUM) {
        OP_LOGE(nodeType, "Input illegal orgCo: %ld, which must in range [1, %lu].", shapeInfo.orgCo, MAX_31_BIT_NUM);
        return false;
    }
    if (shapeInfo.singleCo <= 0 || static_cast<uint64_t>(shapeInfo.singleCo) > MAX_31_BIT_NUM) {
        OP_LOGE(nodeType, "Input illegal SingleCo: %ld, which must in range [1, %lu].", shapeInfo.singleCo,
                MAX_31_BIT_NUM);
        return false;
    }

    if (shapeInfo.singlekH != shapeInfo.orgkH) {
        OP_LOGE(nodeType, "Only support singlekH = orgkH, current singlekH: %ld, orgkH: %ld,", shapeInfo.singlekH,
                shapeInfo.orgkH);
        return false;
    }
    if (shapeInfo.singlekW != shapeInfo.orgkW) {
        OP_LOGE(nodeType, "Only support singlekW = orgkW, current singlekW: %ld, orgkW: %ld", shapeInfo.singlekW,
                shapeInfo.orgkW);
        return false;
    }
    if (shapeInfo.singlekD != shapeInfo.orgkD) {
        OP_LOGE(nodeType, "Only support singlekD = orgkD, current singlekD: %ld, orgkD: %ld", shapeInfo.singlekD,
                shapeInfo.orgkD);
        return false;
    }

    return true;
}

bool Conv3dTiling::CheckWeightShapeBeforeCoreBind()
{
    if (shapeInfo.orgkW <= 0 || static_cast<uint64_t>(shapeInfo.orgkW) > MAX_31_BIT_NUM) {
        OP_LOGE(nodeType, "Input illegal kW: %ld, which must in range [1, %lu].", shapeInfo.orgkW, MAX_31_BIT_NUM);
        return false;
    }
    if (shapeInfo.orgkH <= 0 || static_cast<uint64_t>(shapeInfo.orgkH) > MAX_31_BIT_NUM) {
        OP_LOGE(nodeType, "Input illegal kH: %ld, which must in range [1, %lu].", shapeInfo.orgkH, MAX_31_BIT_NUM);
        return false;
    }
    if (shapeInfo.orgkD <= 0 || static_cast<uint64_t>(shapeInfo.orgkD) > MAX_31_BIT_NUM) {
        OP_LOGE(nodeType, "Input illegal kD: %ld, which must in range [1, %lu].", shapeInfo.orgkD, MAX_31_BIT_NUM);
        return false;
    }
    if (shapeInfo.orgCo <= 0 || static_cast<uint64_t>(shapeInfo.orgCo) > MAX_31_BIT_NUM) {
        OP_LOGE(nodeType, "Input illegal orgCo: %ld, which must in range [1, %lu].", shapeInfo.orgCo, MAX_31_BIT_NUM);
        return false;
    }
    return true;
}

bool Conv3dTiling::CheckShape() { return CheckInputShape(); }

bool Conv3dTiling::CheckFormat()
{
    std::set<std::pair<ConvFormat, ConvFormat>> conv3dSupportFormatSet;
    if (platformInfo.npuArch == NpuArch::DAV_9201) {
        conv3dSupportFormatSet = {{ConvFormat::NCDHW, ConvFormat::NCDHW},
                                  {ConvFormat::NCDHW, ConvFormat::NDHWC},
                                  {ConvFormat::NDHWC, ConvFormat::DHWCN},
                                  {ConvFormat::NCDHW, ConvFormat::FRACTAL_Z_3D}};
    }

    if (conv3dSupportFormatSet.find({descInfo.fMapType.format, descInfo.weightType.format}) ==
        conv3dSupportFormatSet.end()) {
        OP_LOGE(nodeType, "unSupported format combo: fmap format: %s, weight format: %s.",
                FORMAT_TO_STR.at(descInfo.fMapType.format).c_str(),
                FORMAT_TO_STR.at(descInfo.weightType.format).c_str());
        return false;
    }

    return true;
}

bool Conv3dTiling::CheckInputShape()
{
    if (!CheckFeaMapShape()) {
        return false;
    }
    if (!CheckWeightShape()) {
        return false;
    }

    return true;
}

bool Conv3dTiling::CheckShapeBBModePhase1()
{
    if (!CheckFmapShapeBeforeCoreBind()) {
        return false;
    }
    if (!CheckWeightShapeBeforeCoreBind()) {
        return false;
    }
    return true;
}

bool Conv3dTiling::CheckSoc()
{
    if (this->platformInfo.npuArch != NpuArch::DAV_3510 && this->platformInfo.npuArch != NpuArch::DAV_9201 &&
        this->platformInfo.npuArch != NpuArch::DAV_9202) {
        OP_LOGE(nodeType, "current Soc Version does not support");
        return false;
    }
    return true;
}

bool Conv3dTiling::CheckInputParam()
{
    if (!CheckSoc()) {
        return false;
    }
    if (!CheckAlgorithmLimit()) {
        return false;
    }
    if (!CheckAttr()) {
        return false;
    }
    if (!CheckInputShape()) {
        return false;
    }
    if (!CheckInputFormat()) {
        return false;
    }
    if (!CheckDtype()) {
        return false;
    }
    if (!CheckInstructionLimits()) {
        return false;
    }
    return true;
}

bool Conv3dTiling::CheckAlgorithmLimit()
{
    if (isC04Flag) {
        OP_LOGE(nodeType, "conv3d temporarily unSupport C04 format.");
        return false;
    }
    return true;
}

bool Conv3dTiling::CheckAttr()
{
    if (!CheckAttrBeforeCoreBind()) {
        return false;
    }
    if (!CheckQuantUniqueAttr()) {
        return false;
    }
    if (!CheckGroups()) {
        return false;
    }
    return true;
}

bool Conv3dTiling::CheckAttrBBModePhase1()
{
    if (!CheckAttrBeforeCoreBind()) {
        return false;
    }
    if (!CheckGroupsBBModePhase1()) {
        return false;
    }
    return true;
}

bool Conv3dTiling::CheckAttrBeforeCoreBind()
{
    bool padInvalidFlag = (this->attrInfo.padLeft < 0 || this->attrInfo.padRight < 0 || this->attrInfo.padTop < 0 ||
                           this->attrInfo.padBottom < 0 || this->attrInfo.padHead < 0 || this->attrInfo.padTail < 0);
    if (padInvalidFlag) {
        OP_LOGE(nodeType,
                "Illegal attrs have set: padTop=%d, padBottom=%d, padLeft=%d, padRight=%d, padHead=%d, padTail=%d,\
            which must >= 0.",
                this->attrInfo.padTop, this->attrInfo.padBottom, this->attrInfo.padLeft, this->attrInfo.padRight,
                this->attrInfo.padHead, this->attrInfo.padTail);
        return false;
    }

    if (this->attrInfo.strideH <= 0 || this->attrInfo.strideW <= 0 || this->attrInfo.strideD <= 0) {
        OP_LOGE(nodeType, "Illegal attrs have set: strideH=%d, strideW=%d, strideD=%d, which must > 0.",
                this->attrInfo.strideH, this->attrInfo.strideW, this->attrInfo.strideD);
        return false;
    }

    if (this->attrInfo.dilationH <= 0 || this->attrInfo.dilationW <= 0 || this->attrInfo.dilationD <= 0) {
        OP_LOGE(nodeType, "Illegal attrs have set: dilationH=%d, dilationW=%d, dilationD=%d, which must > 0.",
                this->attrInfo.dilationH, this->attrInfo.dilationW, this->attrInfo.dilationD);
        return false;
    }

    return true;
}

bool Conv3dTiling::CheckGroupsBBModePhase1()
{
    if (attrInfo.groups <= 0) {
        OP_LOGE(nodeType, "Illegal attrs have set: groups=%d which must > 0.", attrInfo.groups);
        return false;
    }

    if (this->optGroupFlag) {
        if (shapeInfo.enlarge <= 0) {
            OP_LOGE(nodeType, "Illegal attrs have set: enlarge=%d which must > 0.", shapeInfo.enlarge);
            return false;
        }
    }

    return true;
}

bool Conv3dTiling::CheckDataCopyLimits()
{
    if (descInfo.fMapType.format == ConvFormat::NCDHW) {
        uint64_t loadAL1loop1SrcStrideLimits = MAX_40_BIT_NUM;
        int64_t tmpOrgDi = (shapeInfo.orgDi <= 0) ? 1 : shapeInfo.orgDi;
        uint64_t loadAL1loop1SrcStride = shapeInfo.orgHi * shapeInfo.orgWi * tmpOrgDi *
                                         DTYPE_SIZE_TAB.at(descInfo.fMapType.dtype);
        if (loadAL1loop1SrcStride > loadAL1loop1SrcStrideLimits) {
            OP_LOGE(nodeType,
                    "Fmap shape does not satisfy DataCopy's limits: din(%ld)*hin(%ld)*win(%ld)*datatype size(%u)=%lu, "
                    "must <= %lu",
                    tmpOrgDi, shapeInfo.orgHi, shapeInfo.orgWi, DTYPE_SIZE_TAB.at(descInfo.fMapType.dtype),
                    loadAL1loop1SrcStride, loadAL1loop1SrcStrideLimits);
            return false;
        }
    }
    if (descInfo.fMapType.format == ConvFormat::NDHWC && outputOrder == static_cast<int8_t>(OutputOrder::M)) {
        uint64_t loadAL1SrcNdMatixStride = shapeInfo.orgHi * shapeInfo.orgWi * shapeInfo.orgCi * attrInfo.dilationD;
        if (loadAL1SrcNdMatixStride > MAX_40_BIT_NUM) {
            OP_LOGE(nodeType,
                    "Fmap shape does not satisfy DataCopy's limits: cin(%ld)*hin(%ld)*win(%ld)*dilationD(%d)=%lu, must "
                    "<= %lu",
                    shapeInfo.orgCi, shapeInfo.orgHi, shapeInfo.orgWi, attrInfo.dilationD, loadAL1SrcNdMatixStride,
                    MAX_40_BIT_NUM);
            return false;
        }
    }
    return true;
}

bool Conv3dTiling::CheckFixpipeLimits()
{
    if (descInfo.fMapType.format == ConvFormat::NCDHW) {
        uint64_t fixpipeLoop2DstStrideLimit = MAX_32_BIT_NUM;
        int64_t tmpOrgDo = (shapeInfo.orgDo <= 0) ? 1 : shapeInfo.orgDo;
        uint64_t fixpipeLoop2DstStride = static_cast<uint64_t>(shapeInfo.orgHo) * shapeInfo.orgWo * tmpOrgDo;
        if (fixpipeLoop2DstStride > fixpipeLoop2DstStrideLimit) {
            OP_LOGE(nodeType,
                    "Output shape does not satisfy Fixpipe's limits: dout(%ld)*hout(%ld)*wout(%ld)=%lu, must <= %lu",
                    tmpOrgDo, shapeInfo.orgHo, shapeInfo.orgWo, fixpipeLoop2DstStride, fixpipeLoop2DstStrideLimit);
            return false;
        }
    }
    if (descInfo.fMapType.format == ConvFormat::NDHWC && outputOrder == static_cast<int8_t>(OutputOrder::HW)) {
        uint64_t fixpipeLoop3DstStride = shapeInfo.orgCo * shapeInfo.orgWo;
        if (fixpipeLoop3DstStride > MAX_32_BIT_NUM) {
            OP_LOGE(nodeType, "Output shape does not satisfy Fixpipe's limits: cout(%ld)*wout(%ld)=%lu, must <= %lu",
                    shapeInfo.orgCo, shapeInfo.orgWo, fixpipeLoop3DstStride, MAX_32_BIT_NUM);
            return false;
        }
    }
    return true;
}

bool Conv3dTiling::CheckInstructionLimits()
{
    if (!CheckLoad3DLimits()) {
        OP_LOGE(nodeType, "Check Load3D instruction Limits Failed");
        return false;
    }
    if (!CheckDataCopyLimits()) {
        return false;
    }
    if (!CheckFixpipeLimits()) {
        return false;
    }
    return true;
}

void Conv3dTiling::SetOrgWeightShape(int64_t orgCo, int64_t orgKd, int64_t orgKh, int64_t orgKw)
{
    this->shapeInfo.orgkH = orgKh;
    this->shapeInfo.orgkW = orgKw;
    this->shapeInfo.orgkD = orgKd;
    this->shapeInfo.orgCo = orgCo;
}

void Conv3dTiling::SetSingleWeightShape(int64_t singleCi, int64_t singleKd, int64_t singleKh, int64_t singleKw)
{
    this->shapeInfo.singlekH = singleKh;
    this->shapeInfo.singlekW = singleKw;
    this->shapeInfo.singlekD = singleKd;
    this->shapeInfo.singleCi = singleCi;
}

void Conv3dTiling::SetOrgFmapShape(int64_t orgCi, int64_t orgDi, int64_t orgHi, int64_t orgWi)
{
    this->shapeInfo.orgCi = orgCi;
    this->shapeInfo.orgHi = orgHi;
    this->shapeInfo.orgWi = orgWi;
    this->shapeInfo.orgDi = orgDi;
}

void Conv3dTiling::SetSingleOutputShape(int64_t singleCo, int64_t singleDo, int64_t singleM, int64_t singleBatch)
{
    this->shapeInfo.singleCo = singleCo;
    this->shapeInfo.singleDo = singleDo;
    this->shapeInfo.singleM = singleM;
    this->shapeInfo.singleBatch = singleBatch;
}

void Conv3dTiling::SetSingleOutputShape(int64_t singleCo, int64_t singleDo, int64_t singleHo, int64_t singleWo,
                                        int64_t singleBatch)
{
    this->shapeInfo.singleCo = singleCo;
    this->shapeInfo.singleDo = singleDo;
    this->shapeInfo.singleHo = singleHo;
    this->shapeInfo.singleWo = singleWo;
    this->shapeInfo.singleBatch = singleBatch;
}

void Conv3dTiling::SetWeightType(TPosition pos, ConvFormat format, ConvDtype dtype)
{
    this->descInfo.weightType.pos = pos;
    this->descInfo.weightType.format = format;
    this->descInfo.weightType.dtype = dtype;
}

void Conv3dTiling::SetFmapType(TPosition pos, ConvFormat format, ConvDtype dtype)
{
    this->descInfo.fMapType.pos = pos;
    this->descInfo.fMapType.format = format;
    this->descInfo.fMapType.dtype = dtype;
}

void Conv3dTiling::SetPadding(int64_t padHead, int64_t padTail, int64_t padTop, int64_t padBottom, int64_t padLeft,
                              int64_t padRight)
{
    this->attrInfo.padHead = padHead;
    this->attrInfo.padTail = padTail;
    this->attrInfo.padTop = padTop;
    this->attrInfo.padBottom = padBottom;
    this->attrInfo.padLeft = padLeft;
    this->attrInfo.padRight = padRight;
}

void Conv3dTiling::SetDilation(int64_t dilationH, int64_t dilationW, int64_t dilationD)
{
    this->attrInfo.dilationH = dilationH;
    this->attrInfo.dilationW = dilationW;
    this->attrInfo.dilationD = dilationD;
}

void Conv3dTiling::SetStride(int64_t strideH, int64_t strideW, int64_t strideD)
{
    this->attrInfo.strideH = strideH;
    this->attrInfo.strideW = strideW;
    this->attrInfo.strideD = strideD;
}

void Conv3dTiling::SetBiasType(TPosition pos, ConvFormat format, ConvDtype dtype)
{
    this->hasBias = true;
    this->descInfo.biasType.pos = pos;
    this->descInfo.biasType.format = format;
    this->descInfo.biasType.dtype = dtype;
}

void Conv3dTiling::SetOutputType(TPosition pos, ConvFormat format, ConvDtype dtype)
{
    this->descInfo.outputType.pos = pos;
    this->descInfo.outputType.format = format;
    this->descInfo.outputType.dtype = dtype;
}

void Conv3dTiling::SetGroups(int32_t groups) { attrInfo.groups = groups; }

void Conv3dTiling::SetOptGroupParams(int32_t enlarge, int64_t singleGroups, int64_t singleGroupOpt)
{
    this->optGroupFlag = true;
    shapeInfo.enlarge = enlarge;
    shapeInfo.singleGroups = singleGroups;
    shapeInfo.singleGroupOpt = singleGroupOpt;
}

void Conv3dTiling::CalcOptGroupParams(const optiling::conv_ops_tiling::ConvOriGroupInfo& oriGroupInfo,
                                      optiling::conv_ops_tiling::ConvOptGroupInfo& optGroupInfo) const
{
    if (oriGroupInfo.groups <= 0) {
        OP_LOGE(nodeType, "Illegal params : groups=%lu which must > 0.", oriGroupInfo.groups);
        return;
    }

    if (oriGroupInfo.ciPerGroup <= 0) {
        OP_LOGE(nodeType, "Illegal params : ciPerGroup=%lu which must > 0.", oriGroupInfo.ciPerGroup);
        return;
    }

    if (oriGroupInfo.coPerGroup <= 0) {
        OP_LOGE(nodeType, "Illegal params : coPerGroup=%lu which must > 0.", oriGroupInfo.coPerGroup);
        return;
    }

    uint32_t k0 = CUBE_MKN_TAB.GetMKN(oriGroupInfo.weightDtype, MKN_K_INDEX);
    uint32_t n0 = CUBE_MKN_TAB.GetMKN(oriGroupInfo.weightDtype, MKN_N_INDEX);

    optGroupInfo.enlarge = std::min(Lcm(Lcm(oriGroupInfo.ciPerGroup, k0) / oriGroupInfo.ciPerGroup,
                                        Lcm(oriGroupInfo.coPerGroup, n0) / oriGroupInfo.coPerGroup),
                                    static_cast<uint64_t>(oriGroupInfo.groups));
    optGroupInfo.groupOpt = CeilDiv(oriGroupInfo.groups, optGroupInfo.enlarge);
    optGroupInfo.cinOpt = oriGroupInfo.ciPerGroup * optGroupInfo.enlarge;
    optGroupInfo.coutOpt = oriGroupInfo.coPerGroup * optGroupInfo.enlarge;
}

void Conv3dTiling::SetHF32(bool hf32EnableFlag, bool hf32TransModeFlag = false)
{
    this->hf32Enable = hf32EnableFlag;
    this->hf32TransMode = hf32TransModeFlag;
}

void Conv3dTiling::SetQuantConvFlag(bool quantConvEnable) { this->quantConvFlag = quantConvEnable; }

void Conv3dTiling::SetScaleType(TPosition pos, ConvFormat format, ConvDtype dtype)
{
    this->hasScale = true;
    this->descInfo.scaleType.pos = pos;
    this->descInfo.scaleType.dtype = dtype;
    this->descInfo.scaleType.format = format;
}

void Conv3dTiling::SetFixpipeParams(const optiling::conv_ops_tiling::FixpipeInfo& fixpipeInfo)
{
    shapeInfo.quantMode0 = fixpipeInfo.quantMode0;
    shapeInfo.reluMode0 = fixpipeInfo.reluMode0;
    shapeInfo.clipMode0 = fixpipeInfo.clipMode0;
    shapeInfo.quantMode1 = fixpipeInfo.quantMode1;
    shapeInfo.reluMode1 = fixpipeInfo.reluMode1;
    shapeInfo.clipMode1 = fixpipeInfo.clipMode1;
    shapeInfo.dualOutput = fixpipeInfo.dualOutput;
    shapeInfo.channelWiseCoeff = fixpipeInfo.channelWiseCoeff;
}

void Conv3dTiling::SetOffsetx(int8_t offsetx) { attrInfo.offsetx = offsetx; }

void Conv3dTiling::SetRoundMode(int8_t roundMode) { attrInfo.roundMode = roundMode; }

void Conv3dTiling::SetShape(optiling::conv_ops_tiling::ConvAscendcTilingFlag flagInfo,
                            optiling::conv_ops_tiling::ConvAscendcShapesInfo convShapeInfo,
                            optiling::conv_ops_tiling::ConvOpsConstParams convOpsConstParams,
                            optiling::conv_ops_tiling::NumBlocksRes numBlocksRes)
{
    SetOrgWeightShape(static_cast<int64_t>(convShapeInfo.co), static_cast<int64_t>(convShapeInfo.kd),
                      static_cast<int64_t>(convShapeInfo.kh), static_cast<int64_t>(convShapeInfo.kw));
    SetOrgFmapShape(static_cast<int64_t>(convShapeInfo.ci), static_cast<int64_t>(convShapeInfo.di),
                    static_cast<int64_t>(convShapeInfo.hi), static_cast<int64_t>(convShapeInfo.wi));

    uint64_t singleCoreCi = convShapeInfo.ci;
    SetSingleWeightShape(static_cast<int64_t>(singleCoreCi), static_cast<int64_t>(convShapeInfo.kd),
                         static_cast<int64_t>(convShapeInfo.kh), static_cast<int64_t>(convShapeInfo.kw));

    uint64_t curCo = convShapeInfo.co;
    int64_t singleCoreCo = ConvCeilDiv(ConvAlignB(curCo, convOpsConstParams.n0), numBlocksRes.nDim);
    int64_t singleCoreDo = ConvCeilDiv(convShapeInfo.dout, numBlocksRes.doDim);
    int64_t singleCoreBatch = ConvCeilDiv(convShapeInfo.batch, numBlocksRes.batchDim);
    int64_t singleCoreHo = 0;
    int64_t singleCoreMo = 0;
    if (flagInfo.mSplitModeFlag) {
        singleCoreMo = ConvCeilDiv(ConvAlignB(convShapeInfo.ho * convShapeInfo.wo, convOpsConstParams.m0),
                                   numBlocksRes.mDim);
        SetSingleOutputShape(singleCoreCo, singleCoreDo, singleCoreMo, singleCoreBatch);
    } else {
        singleCoreHo = ConvCeilDiv(convShapeInfo.ho, numBlocksRes.hoDim);
        SetSingleOutputShape(singleCoreCo, singleCoreDo, singleCoreHo, static_cast<int64_t>(convShapeInfo.wo),
                             singleCoreBatch);
    }
}

int64_t Conv3dTiling::GetTilingData(optiling::conv_ops_tiling::ConvAscendcAttrInfo convAttrInfo,
                                    optiling::conv_ops_tiling::ConvAscendcDescInfo convDescInfo,
                                    optiling::conv_ops_tiling::ConvAscendcTilingFlag flagInfo,
                                    optiling::conv_ops_tiling::ConvAscendcShapesInfo convShapeInfo,
                                    optiling::conv_ops_tiling::ConvOpsConstParams convOpsConstParams,
                                    optiling::conv_ops_tiling::NumBlocksRes numBlocksRes,
                                    Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tilingData)
{
    SetShape(flagInfo, convShapeInfo, convOpsConstParams, numBlocksRes);
    bool hf32TransModeEnable = false;
    bool isHF32 = (convAttrInfo.hf32Mode == 1);
    if (isHF32) {
        SetHF32(isHF32, hf32TransModeEnable);
    }

    int8_t outputOrderFlag = flagInfo.mSplitModeFlag ? 1 : 0;
    SetOutputOrder(outputOrderFlag);
    SetPadding(static_cast<int64_t>(convAttrInfo.padHead), static_cast<int64_t>(convAttrInfo.padTail),
               static_cast<int64_t>(convAttrInfo.padTop), static_cast<int64_t>(convAttrInfo.padBottom),
               static_cast<int64_t>(convAttrInfo.padLeft), static_cast<int64_t>(convAttrInfo.padRight));
    SetDilation(static_cast<int64_t>(convAttrInfo.dilationH), static_cast<int64_t>(convAttrInfo.dilationW),
                static_cast<int64_t>(convAttrInfo.dilationD));
    SetStride(static_cast<int64_t>(convAttrInfo.strideH), static_cast<int64_t>(convAttrInfo.strideW),
              static_cast<int64_t>(convAttrInfo.strideD));
    SetGroups(static_cast<int32_t>(convAttrInfo.groups));

    SetWeightType(TPosition::GM, optiling::conv_ops_tiling::formatMap[convDescInfo.weightFormat],
                  optiling::conv_ops_tiling::dtypeMap[convDescInfo.weightDtype]);
    SetFmapType(TPosition::GM, optiling::conv_ops_tiling::formatMap[convDescInfo.fMapFormat],
                optiling::conv_ops_tiling::dtypeMap[convDescInfo.fMapDtype]);
    SetOutputType(TPosition::CO1, optiling::conv_ops_tiling::formatMap[convDescInfo.outFormat],
                  optiling::conv_ops_tiling::dtypeMap[convDescInfo.outDtype]);
    SetQuantConvFlag(flagInfo.quantFlag);
    SetOffsetx(static_cast<int8_t>(convAttrInfo.offsetx));
    SetRoundMode(static_cast<int8_t>(convAttrInfo.roundMode));

    if (flagInfo.hasBias) {
        SetBiasType(TPosition::GM, optiling::conv_ops_tiling::formatMap[convDescInfo.biasFormat],
                    optiling::conv_ops_tiling::dtypeMap[convDescInfo.biasDtype]);
    }

    if (GetTiling(tilingData) == -1) {
        return -1;
    }

    return 0;
}

bool Conv3dTiling::GetTiling(conv_tiling::BasicBlockInfo& basicBlockInfo,
                             Ops::NN::Conv3dV2::Conv3DV2TilingDataV2& tiling,
                             std::shared_ptr<conv_tiling::ConvAPIStrategy> apiStrategy)
{
    if (!CheckTilingAlgorithmType(basicBlockInfo, BB_PHASE_2)) {
        OP_LOGE(nodeType, "conv3d api tiling check params failed.");
        return false;
    }
    InitFlag();
    Infer5hdShape();

    platformInfo.abL1mte2BandWidthCof = GetBandWidthCof();

    conv_tiling_algo_bb::ConvTilingAlgorithmBBmode bbAlgo(this, basicBlockInfo, apiStrategy);
    int64_t ret = bbAlgo.Process();
    if (ret == -1) {
        OP_LOGE(nodeType, "conv3d BBmode api tiling compute failed.");
        return false;
    }
    ret = CheckTilingRes();
    if (ret == -1) {
        OP_LOGE(nodeType, "conv3d BBmode api tiling check tiling result failed.");
        return false;
    }
    SetTilingData(tiling);
    return true;
}

bool Conv3dTiling::CheckBBmodeLimits(BasicBlockInfo& basicBlockInfo)
{
    int64_t groups = attrInfo.groups;
    if (optGroupFlag) {
        groups = shapeInfo.singleGroupOpt;
    }
    if (shapeInfo.orgDo * CeilDiv(shapeInfo.orgWo * shapeInfo.orgHo, basicBlockInfo.mTile) *
            CeilDiv(shapeInfo.orgCo, basicBlockInfo.nTile) * basicBlockInfo.batch * groups <=
        basicBlockInfo.aicoreNum) {
        return false;
    }
    int64_t biasSize = 0;
    int64_t scaleSize = 0;
    if (hasBias) {
        biasSize = DTYPE_SIZE_TAB.at(descInfo.biasType.dtype) * basicBlockInfo.nTile;
    }
    if (hasScale) {
        scaleSize = static_cast<int64_t>(shapeInfo.channelWiseCoeff * DTYPE_SIZE_TAB.at(descInfo.scaleType.dtype) *
                                         basicBlockInfo.nTile);
    }
    int64_t availableL1Size = platformInfo.l1Size - biasSize - scaleSize;
    int64_t fMapDtypeSize = static_cast<int64_t>(DTYPE_SIZE_TAB.at(descInfo.fMapType.dtype));
    int64_t maxHiWiL1 = availableL1Size / fMapDtypeSize / static_cast<int64_t>(CONST_VALUE_2) /
                        static_cast<int64_t>(cubeInfo.k0);
    if (maxHiWiL1 <= 0) {
        return false;
    }
    int64_t maxhiL1 = maxHiWiL1 / shapeInfo.orgWi;
    if (maxhiL1 <= static_cast<int64_t>(CONST_VALUE_2)) {
        return false;
    }
    if (basicBlockInfo.mTile < cubeInfo.m0 || basicBlockInfo.nTile < cubeInfo.n0) {
        return false;
    }
    return true;
}

} // namespace conv_tiling
