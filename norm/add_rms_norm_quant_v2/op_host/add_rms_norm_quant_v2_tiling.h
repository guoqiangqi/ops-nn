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
 * \file add_rms_norm_quant_v2_tiling.h
 * \brief V2 RegBase tiling definitions (independent from V1)
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_QUANT_V2_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_QUANT_V2_H_

#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "op_host/tiling_base.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddRmsNormQuantV2RegbaseTilingData)
TILING_DATA_FIELD_DEF(uint64_t, numM);
TILING_DATA_FIELD_DEF(uint64_t, numN);
TILING_DATA_FIELD_DEF(uint64_t, baseM);
TILING_DATA_FIELD_DEF(uint64_t, baseN);
TILING_DATA_FIELD_DEF(uint64_t, baseNReduceAlign);
TILING_DATA_FIELD_DEF(uint64_t, baseNDtypeAlign);
TILING_DATA_FIELD_DEF(uint64_t, powerLoop);
TILING_DATA_FIELD_DEF(uint64_t, powerSplit);
TILING_DATA_FIELD_DEF(uint64_t, mPerCore);
TILING_DATA_FIELD_DEF(uint64_t, mLastCore);
TILING_DATA_FIELD_DEF(float, avgFactor);
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(uint32_t, divMode);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2000, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2001, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2002, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2010, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2011, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2012, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2020, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2021, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2022, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2030, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2031, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2032, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2040, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2041, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2042, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2050, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2051, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2052, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2060, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2061, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2062, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2070, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2071, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2072, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2100, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2101, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2102, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2110, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2111, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2112, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2120, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2121, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2122, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2130, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2131, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2132, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2140, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2141, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2142, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2150, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2151, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2152, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2160, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2161, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2162, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2170, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2171, AddRmsNormQuantV2RegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2172, AddRmsNormQuantV2RegbaseTilingData)

constexpr uint32_t V2_TILING_OFFSET_REGBASE = 2000;

struct AddRmsNormQuantV2CompileInfo {
    platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    uint64_t totalCoreNum = 0;
    uint64_t maxUbSize = 0;
};

struct AddRmsNormQuantV2RegbaseTilingParams {
    uint64_t maxUbSize{0};
    uint64_t totalCoreNum{0};
    uint64_t vecLength{0};
    uint64_t numM{0};
    uint64_t numN{0};
    uint64_t xDtypeSize{0};
    uint64_t quantDtypeSize{0};
    uint64_t zeroPointDtypeSize{0};
    uint64_t xDtypeAlignNum{0};
    uint64_t xReduceAlignNum{0};
    uint64_t quantDtypeAlignNum{0};
    uint64_t zeroPointDtypeAlignNum{0};
    uint64_t baseM{0};
    uint64_t baseN{0};
    uint64_t baseNB8Align{0};
    uint64_t baseNDtypeAlign{0};
    uint64_t baseNQuantAlign{0};
    uint64_t baseNReduceAlign{0};
    uint64_t reduceBufLenAlign{0};
    uint64_t powerLoop{0};
    uint64_t powerSplit{0};
    uint64_t mPerCore{0};
    uint64_t mLastCore{0};
    uint64_t usedCoreNum{0};
    uint64_t workspaceSize{0};
    uint64_t tilingType{0};
    float avgFactor{0};
    float epsilon{0};
    uint32_t quantBufCnt{0};
    bool divMode{false};
    bool hasScales2{false};
    bool hasZeroPoints1{false};
    bool hasZeroPoints2{false};
    bool hasY2{false};
    bool hasBeta{false};
    bool hasResOut{false};
    bool needGetCompileInfo{false};
};

class AddRmsNormQuantV2RegbaseTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit AddRmsNormQuantV2RegbaseTiling(gert::TilingContext* tilingContext)
        : Ops::NN::Optiling::TilingBaseClass(tilingContext)
    {}
    ~AddRmsNormQuantV2RegbaseTiling() override
    {}

    const string nodeName = "AddRmsNormQuantV2Regbase";
    AddRmsNormQuantV2RegbaseTilingData tilingData;
    AddRmsNormQuantV2RegbaseTilingParams tilingParams;

    bool CheckShapeBC(
        const gert::StorageShape* srcBcShape, const gert::StorageShape* srcShape, string srcBcName, string srcName);
    ge::graphStatus CheckDtypeVaild(
        ge::DataType& srcDtype, std::vector<ge::DataType>& supportDtypeList, string srcName);
    bool CheckShapeNull();
    void CheckOptionalInput();
    bool CheckInputShapeDim();
    bool CheckMainInputShapes(
        const gert::StorageShape* x1Shape, const gert::StorageShape* x2Shape,
        const gert::StorageShape* y1Shape, const gert::StorageShape* y2Shape,
        const gert::StorageShape* xShape, const gert::StorageShape* resOutShape);
    bool CheckQuantParamShapes(
        const gert::StorageShape* gammaShape, const gert::StorageShape* scales1Shape,
        const gert::StorageShape* scales2Shape, const gert::StorageShape* zeroPoints1Shape,
        const gert::StorageShape* zeroPoints2Shape);
    bool CheckInputShapeValue();
    bool CheckInputDtype();
    bool CheckOutputDtype();
    ge::graphStatus SetInputParams();
    uint64_t CalUBTotalSize(uint64_t baseM, uint64_t baseN, const uint32_t tilingType);
    int64_t CalFullLoadBaseM(uint64_t baseN, int64_t& tmpPower);
    ge::graphStatus SetTilingParams();
    void SetTilingData();
    void PrintTilingData();

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
};

} // namespace optiling

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_QUANT_V2_H_
