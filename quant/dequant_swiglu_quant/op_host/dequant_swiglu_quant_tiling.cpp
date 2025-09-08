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
 * \file dequant_swiglu_quant_tiling.cpp
 * \brief
 */

#include "dequant_swiglu_quant_tiling.h"
#include "swi_glu_tiling.h"

using Ops::NN::Optiling::TilingRegistry;
// using namespace AscendC;
using namespace ge;
namespace optiling
{
constexpr int64_t ATTR_ACTIVATE_LEFT_INDEX = 0;
constexpr int64_t ATTR_QUANT_MODE_INDEX = 1;
constexpr int64_t X_INDEX = 0;
constexpr int64_t WEIGHT_SCALE_INDEX = 1;
constexpr int64_t ACTIVATION_SCALE_INDEX = 2;
constexpr int64_t BIAS_INDEX = 3;
constexpr int64_t QUANT_SCALE_INDEX = 4;
constexpr int64_t QUANT_OFFSET_INDEX = 5;
constexpr int64_t INPUT_GROUP_INDEX = 6;
constexpr int64_t Y_INDEX = 0;
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t BLOCK_ELEM = BLOCK_SIZE / static_cast<int64_t>(sizeof(float));
constexpr uint64_t WORKSPACE_SIZE = 32;
// define tiling key offset
constexpr uint64_t TILING_KEY_HAS_GROUP = 100000000;
constexpr uint64_t TILING_KEY_NO_GROUP = 200000000;
// define cut by group
constexpr uint64_t TILING_KEY_CUT_GROUP = 10000000;
// quant_scale tiling offset
constexpr uint64_t TILING_KEY_QS_DTYPE = 100;
constexpr int64_t UB_REVERSE = 1024;
constexpr int64_t SWI_FACTOR = 2;
constexpr int64_t QUANT_MODE_DYNAMIC = 1;
constexpr int64_t PERFORMANCE_H_2048 = 2048;
constexpr int64_t PERFORMANCE_H_4096 = 4096;
constexpr int64_t PERFORMANCE_CORE_NUM = 36;
constexpr int64_t PERFORMANCE_UB_FACTOR = static_cast<int64_t>(4096) * 4;

constexpr int QUANT_SCALE_DTYPE_BF16 = 2;
constexpr int QUANT_SCALE_DTYPE_FP32 = 0;
constexpr int QUANT_SCALE_DTYPE_FP16 = 1;
constexpr int DIM_SIZE_2 = 2;

static const std::set<ge::DataType> SUPPORT_DTYPE = {ge::DT_INT32, ge::DT_BF16};
static const std::map<std::string, int64_t> SUPPORT_QUANT_MODE = {{"dynamic", 1}};

ge::graphStatus DequantSwigluQuantDskTiling::GetPlatformInfo() {
  auto platformInfo = context_->GetPlatformInfo();
  if (platformInfo == nullptr) {
    auto compileInfoPtr = reinterpret_cast<const DequantSwigluQuantCompileInfo*>(context_->GetCompileInfo());
    OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context_, "compile info is null"),
                    return ge::GRAPH_FAILED);
    coreNum_ = compileInfoPtr->coreNum;
    ubSize_ = compileInfoPtr->ubSize;
  } else {
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    coreNum_ = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    ubSize_ = ubSizePlatForm;
    socVersion = ascendcPlatform.GetSocVersion();
  }

  maxPreCore_ = static_cast<int64_t>(coreNum_);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus DequantSwigluQuantDskTiling::CheckDtype() {
  auto xPtr = context_->GetInputDesc(X_INDEX);
  OP_CHECK_NULL_WITH_CONTEXT(context_, xPtr);
  auto xDtype = xPtr->GetDataType();
  OP_CHECK_IF((SUPPORT_DTYPE.find(xDtype) == SUPPORT_DTYPE.end()),
                  OP_LOGE(context_->GetNodeName(), "x dtype only support int32 or bfloat16, please check."),
                  return ge::GRAPH_FAILED);
  tilingData_.set_groupIndexDtype(-1);
  if (hasGroupIndex_) {
    auto groupIndexPtr = context_->GetOptionalInputDesc(INPUT_GROUP_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, groupIndexPtr);
    auto groupIndexDtype = groupIndexPtr->GetDataType();
    bool dtypeInValid = groupIndexDtype != ge::DT_INT64;
    OP_CHECK_IF(
        dtypeInValid,
        OP_LOGE(context_->GetNodeName(), "group_index dtype only support int64, please check!"),
        return ge::GRAPH_FAILED);
    tilingData_.set_groupIndexDtype(1);
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus DequantSwigluQuantDskTiling::CheckForModeDynamic() {
  bool dtypeInValid;
  auto xPtr = context_->GetInputDesc(X_INDEX);
  OP_CHECK_NULL_WITH_CONTEXT(context_, xPtr);
  auto xDtype = xPtr->GetDataType();
  if (xDtype == ge::DT_INT32) {
    auto weightScalePtr = context_->GetOptionalInputDesc(WEIGHT_SCALE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, weightScalePtr);
    auto weightScaleDtype = weightScalePtr->GetDataType();
    dtypeInValid = weightScaleDtype != ge::DT_FLOAT;
    OP_CHECK_IF(dtypeInValid,
                    OP_LOGE(context_->GetNodeName(),
                                                    "weight_scale dtype only support float32, please check."),
                    return ge::GRAPH_FAILED);

    auto activationScalePtr = context_->GetOptionalInputDesc(ACTIVATION_SCALE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, activationScalePtr);
    auto activationScaleDtype = activationScalePtr->GetDataType();
    dtypeInValid = activationScaleDtype != ge::DT_FLOAT;
    OP_CHECK_IF(dtypeInValid,
                    OP_LOGE(context_->GetNodeName(),
                                                    "activation_scale dtype only support float32, please check."),
                    return ge::GRAPH_FAILED);
    auto activationScaleShapePtr = context_->GetOptionalInputShape(ACTIVATION_SCALE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, activationScaleShapePtr);
    auto activationScaleShape = activationScaleShapePtr->GetStorageShape();
    int64_t activationScaleNum = activationScaleShape.GetShapeSize();

    OP_CHECK_IF(
        activationScaleNum != inDimx_,
        OP_LOGE(
            context_->GetNodeName(),
            "activation_scale num(%ld) must be equal to the tokens num(%ld), please check.",
            activationScaleNum, inDimx_),
        return ge::GRAPH_FAILED);
  }

  if (xDtype == ge::DT_BF16 && hasGroupIndex_) {
    auto shapeGroupIndex = context_->GetOptionalInputShape(INPUT_GROUP_INDEX);
    const gert::Shape& inputShapeGroupIndex = shapeGroupIndex->GetStorageShape();
    OP_CHECK_IF(inputShapeGroupIndex.GetDimNum() != 1,
                    OP_LOGE(context_->GetNodeName(),
                                                    "groupIndex only support 1D Tensor now, please check."),
                    return ge::GRAPH_FAILED);
  }

  auto quantScalePtr = context_->GetOptionalInputDesc(QUANT_SCALE_INDEX);
  if (quantScalePtr == nullptr) {
    tilingData_.set_quantScaleDtype(0);
    tilingData_.set_needSmoothScale(0);
  } else {
    tilingData_.set_needSmoothScale(1);
    auto quantScaleDtype = quantScalePtr->GetDataType();
    dtypeInValid =
        quantScaleDtype != ge::DT_FLOAT && quantScaleDtype != ge::DT_FLOAT16 && quantScaleDtype != ge::DT_BF16;
    OP_CHECK_IF(
        dtypeInValid,
        OP_LOGE(context_->GetNodeName(),
                                        "quant_scale dtype only support float32 or float16 or bfloat16, please check."),
        return ge::GRAPH_FAILED);
    tilingData_.set_quantScaleDtype(QUANT_SCALE_DTYPE_BF16);
    if (quantScaleDtype == ge::DT_FLOAT) {
      tilingData_.set_quantScaleDtype(QUANT_SCALE_DTYPE_FP32);
    } else if (quantScaleDtype == ge::DT_FLOAT16) {
      tilingData_.set_quantScaleDtype(QUANT_SCALE_DTYPE_FP16);
    }
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus DequantSwigluQuantDskTiling::GetAttr() {
  auto* attrs = context_->GetAttrs();
  OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

  auto* attrActivateLeft = attrs->GetAttrPointer<bool>(ATTR_ACTIVATE_LEFT_INDEX);
  actRight_ = (attrActivateLeft == nullptr || *attrActivateLeft == false) ? 1 : 0;
  std::string quantMode = attrs->GetAttrPointer<char>(ATTR_QUANT_MODE_INDEX);
  auto it = SUPPORT_QUANT_MODE.find(quantMode);
  OP_CHECK_IF(it == SUPPORT_QUANT_MODE.end(),
                  OP_LOGE(context_->GetNodeName(),
                                                  "attr quant_mode only support dynamic currently, please check."),
                  return ge::GRAPH_FAILED);
  quantMode_ = it->second;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus DequantSwigluQuantDskTiling::CheckScaleShapeWithDim(const int64_t scaleInputIdx,
                                                                    const int64_t expectDim) {
  // check weight scale
  auto scalePtr = context_->GetOptionalInputShape(scaleInputIdx);
  if (scalePtr == nullptr) {
    return ge::GRAPH_SUCCESS;
  }
  auto scaleShape = scalePtr->GetStorageShape();
  OP_CHECK_IF(scaleShape.GetDimNum() < 1,
                  OP_LOGE(context_->GetNodeName(), "Scale shape len must > 0, but is %s",
                                                  Ops::Base::ToString(scaleShape).c_str()),
                  return ge::GRAPH_FAILED);
  OP_CHECK_IF(scaleShape.GetDim(scaleShape.GetDimNum() - 1) != expectDim,
                  OP_LOGE(context_->GetNodeName(), "ScaleShape[-1] must be %ld, but is %ld",
                                                  expectDim, scaleShape.GetDim(scaleShape.GetDimNum() - 1)),
                  return ge::GRAPH_FAILED);
  if (groupNum_ > 1) {
    // check with group index
    OP_CHECK_IF(
        scaleShape.GetDimNum() != DIM_SIZE_2,
        OP_LOGE(context_->GetNodeName(),
                                        "Scaleshape len must be 2d(like [groupNum, 2H] in groupmode, but is %s",
                                        Ops::Base::ToString(scaleShape).c_str()),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        scaleShape.GetDim(0) != groupNum_,
        OP_LOGE(context_->GetNodeName(), "ScaleShape[0] be groupNum[%ld], but is [%ld]",
                                        groupNum_, scaleShape.GetDim(0)),
        return ge::GRAPH_FAILED);
  } else {
    OP_CHECK_IF(
        scaleShape.GetDimNum() > DIM_SIZE_2,
        OP_LOGE(context_->GetNodeName(), "ScaleShape Len must <= 2, but is %s",
                                        Ops::Base::ToString(scaleShape).c_str()),
        return ge::GRAPH_FAILED);
    int64_t groupNumFromScale = scaleShape.GetDimNum() <= 1 ? 1 : scaleShape.GetDim(0);
    OP_CHECK_IF(
        groupNumFromScale != 1,
        OP_LOGE(context_->GetNodeName(), "ScaleShape must be [1, 2H] or [2H], but is %s",
                                        Ops::Base::ToString(scaleShape).c_str()),
        return ge::GRAPH_FAILED);
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus DequantSwigluQuantDskTiling::GetShapeAttrsInfo() {
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus DequantSwigluQuantDskTiling::GetShapeAttrsInfoInner() {
  if (!IsPerformanceAndGroupIndexBrach()) {
    return ge::GRAPH_SUCCESS;
  }
  auto shapeX = context_->GetInputShape(0);
  OP_CHECK_NULL_WITH_CONTEXT(context_, shapeX);
  const gert::Shape& inputShapeX = shapeX->GetStorageShape();

  int64_t inputShapeXTotalNum = inputShapeX.GetShapeSize();
  int64_t inputShapeXRank = inputShapeX.GetDimNum();
  inDimy_ = inputShapeX.GetDim(inputShapeXRank - 1);
  inDimx_ = inputShapeXTotalNum / inDimy_;
  auto shapeY = context_->GetOutputShape(0);
  OP_CHECK_NULL_WITH_CONTEXT(context_, shapeY);
  const gert::Shape& outputShapeY = shapeY->GetStorageShape();
  outDimy_ = outputShapeY.GetDim(inputShapeXRank - 1);

  OP_CHECK_IF(inDimy_ % (BLOCK_SIZE * SWI_FACTOR) != 0,
                  OP_LOGE(context_->GetNodeName(),
                                                  "only support lastdimSize being divided by 64, but is %ld", inDimy_),
                  return ge::GRAPH_FAILED);

  auto shapeGroupIndex = context_->GetOptionalInputShape(INPUT_GROUP_INDEX);
  hasGroupIndex_ = shapeGroupIndex != nullptr;
  groupNum_ = 0;
  speGroupType_ = false;
  if (hasGroupIndex_) {
    const gert::Shape& inputShapeGroupIndex = shapeGroupIndex->GetStorageShape();
    groupNum_ = inputShapeGroupIndex.GetDimNum() == 0 ? 1 : inputShapeGroupIndex.GetDim(0);
    speGroupType_ = inputShapeGroupIndex.GetDimNum() == DIM_SIZE_2;
  }

  OP_CHECK_IF(GetAttr() != ge::GRAPH_SUCCESS,
                  OP_LOGE(context_->GetNodeName(), "get attr failed."),
                  return ge::GRAPH_FAILED);

  auto biasShapePtr = context_->GetOptionalInputShape(BIAS_INDEX);
  OP_CHECK_IF(biasShapePtr != nullptr,
                  OP_LOGE(context_->GetNodeName(),
                                                  "bias only support None in group mode now, please check."),
                  return ge::GRAPH_FAILED);
  auto offsetPtr = context_->GetOptionalInputShape(QUANT_OFFSET_INDEX);
  OP_CHECK_IF(offsetPtr != nullptr,
                  OP_LOGE(context_->GetNodeName(),
                                                  "quantOffert only support None in group mode now, please check."),
                  return ge::GRAPH_FAILED);
  OP_CHECK_IF(CheckDtype() != ge::GRAPH_SUCCESS,
                  OP_LOGE(context_->GetNodeName(), "dtype check failed."),
                  return ge::GRAPH_FAILED);
  OP_CHECK_IF(CheckScaleShapeWithDim(WEIGHT_SCALE_INDEX, inDimy_) != ge::GRAPH_SUCCESS,
                  OP_LOGE(context_->GetNodeName(), "weight scale shape check failed."),
                  return ge::GRAPH_FAILED);
  OP_CHECK_IF(CheckScaleShapeWithDim(QUANT_SCALE_INDEX, outDimy_) != ge::GRAPH_SUCCESS,
                  OP_LOGE(context_->GetNodeName(), "quant scale shape check failed."),
                  return ge::GRAPH_FAILED);
  if (quantMode_ == QUANT_MODE_DYNAMIC) {
    OP_CHECK_IF(CheckForModeDynamic() != ge::GRAPH_SUCCESS,
                    OP_LOGE(context_->GetNodeName(), "CheckForModeDynamic failed."),
                    return ge::GRAPH_FAILED);
  }
  return ge::GRAPH_SUCCESS;
}

bool DequantSwigluQuantDskTiling::IsPerformanceAndGroupIndexBrach() {
  auto shapeGroupIndex = context_->GetOptionalInputShape(INPUT_GROUP_INDEX);
  if (shapeGroupIndex != nullptr) {
    return true;
  }
  return false;
}

bool DequantSwigluQuantDskTiling::IsCapable() {
  if (socVersion == platform_ascendc::SocVersion::ASCEND910_95) {
    return false;
  }
  return IsPerformanceAndGroupIndexBrach();
}

ge::graphStatus DequantSwigluQuantDskTiling::DoOpTiling() {
  if (GetShapeAttrsInfoInner() == ge::GRAPH_FAILED) {
    return ge::GRAPH_FAILED;
  }
  auto inputShapeX = context_->GetInputShape(0);
  OP_CHECK_NULL_WITH_CONTEXT(context_, inputShapeX);

  /* 切分计算逻辑
  x used mem: [UbFactorDimx, outDimy_ * 2] dtype: float
  activation_scale used mem: [UbFactorDimx, 8] dtype: float
  weight_scale used mem: [UbFactorDimx, outDimy_ * 2] dtype: float
  quant_scale used mem: [1, outDimy_] dtype: float
  y used mem: [UbFactorDimx, outDimy_] dtype: int8_t
  scale used mem: [UbFactorDimx,] dtype: float
  tmp used mem: [UbFactorDimx, outDimy_ * 2] dtype: float
  x, activation_scale enable db
  ub reverse 1024B
  */
  int64_t db = 2;
  // UbFactorDimx is 1,compute maxOutDimy
  int64_t numerator = ubSize_ - UB_REVERSE - BLOCK_SIZE - static_cast<int64_t>(db * BLOCK_ELEM * sizeof(float) - sizeof(float));
  int64_t denominator =
      5 * sizeof(float) + db * SWI_FACTOR * sizeof(float) + sizeof(int8_t);  // 和dimy相关的buffer，计算分母
  int64_t maxOutDimy = static_cast<int64_t>(numerator / denominator);
  maxOutDimy = maxOutDimy / BLOCK_SIZE * BLOCK_SIZE;
  int64_t maxInDimy = static_cast<int64_t>(maxOutDimy * SWI_FACTOR);
  OP_LOGI(context_->GetNodeName(), "Get maxInDimy[%ld]", maxInDimy);
  OP_CHECK_IF(inDimy_ > maxInDimy,
                  OP_LOGE(context_->GetNodeName(),
                                                  "only support lastdimSize <= %ld, but is %ld", maxInDimy, inDimy_),
                  return ge::GRAPH_FAILED);

  // compute ubFactorDimx
  numerator = ubSize_ - UB_REVERSE - outDimy_ * static_cast<int64_t>(sizeof(float)) - BLOCK_SIZE;  // 减去固定buffer
  denominator = db * (outDimy_ * SWI_FACTOR + BLOCK_ELEM) * sizeof(float) + outDimy_ * sizeof(int8_t) + sizeof(float) +
                outDimy_ * SWI_FACTOR * sizeof(float) +
                outDimy_ * SWI_FACTOR * sizeof(float);  // 和dimx相关的buffer，计算分母
  int64_t ubFactorDimx = static_cast<int64_t>(numerator / denominator);
  ubFactorDimx = std::min(ubFactorDimx, inDimx_);
  // special ub cut for 2048 4096
  ubFactorDimx =
      (inDimy_ == PERFORMANCE_H_2048 || inDimy_ == PERFORMANCE_H_4096) ? PERFORMANCE_UB_FACTOR / inDimy_ : ubFactorDimx;
  maxPreCore_ = (inDimx_ + ubFactorDimx - 1) / ubFactorDimx;
  maxPreCore_ = std::min(maxPreCore_, static_cast<int64_t>(PERFORMANCE_CORE_NUM));
  maxPreCore_ = std::min(maxPreCore_, static_cast<int64_t>(coreNum_));
  tilingKey_ = hasGroupIndex_ ? TILING_KEY_HAS_GROUP : TILING_KEY_NO_GROUP;
  // add quant scale offet to tilingKey_
  tilingKey_ += TILING_KEY_QS_DTYPE * tilingData_.get_quantScaleDtype();
  // 特殊speGroupType_ 同时 专家数大于64 同时 平均groupNum_tokens数小于16时按照groupnum分核
  if (speGroupType_ && (groupNum_ >= 64 && inDimx_ / groupNum_ <= 16)) {
    tilingKey_ += TILING_KEY_CUT_GROUP;
    // pre cut num by coreNum_ and total tokens
    maxPreCore_ = std::min(static_cast<int64_t>(coreNum_), static_cast<int64_t>(inDimx_));
  }
  tilingData_.set_inDimx(inDimx_);
  tilingData_.set_inDimy(inDimy_);
  tilingData_.set_outDimy(outDimy_);
  tilingData_.set_UbFactorDimx(ubFactorDimx);
  tilingData_.set_UbFactorDimy(outDimy_);
  tilingData_.set_usedCoreNum(maxPreCore_);
  tilingData_.set_maxCoreNum(maxPreCore_);
  tilingData_.set_inGroupNum(groupNum_);
  tilingData_.set_quantMode(quantMode_);
  tilingData_.set_actRight(actRight_);
  tilingData_.set_speGroupType(static_cast<int64_t>(speGroupType_));

  return ge::GRAPH_SUCCESS;
}

void DequantSwigluQuantDskTiling::DumpTilingInfo() {
  std::ostringstream info;
  info << "inDimx_: " << tilingData_.get_inDimx();
  info << ", inDimy_: " << tilingData_.get_inDimy();
  info << ", outDimy: " << tilingData_.get_outDimy();
  info << ", UbFactorDimx: " << tilingData_.get_UbFactorDimx();
  info << ", UbFactorDimy: " << tilingData_.get_UbFactorDimy();
  info << ", usedCoreNum: " << tilingData_.get_usedCoreNum();
  info << ", maxCoreNum: " << tilingData_.get_maxCoreNum();
  info << ", inGroupNum: " << tilingData_.get_inGroupNum();
  info << ", quantMode: " << tilingData_.get_quantMode();
  info << ", actRight: " << tilingData_.get_actRight();
  info << ", tilingKey: " << tilingKey_;
  OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

ge::graphStatus DequantSwigluQuantDskTiling::DoLibApiTiling() {
  return ge::GRAPH_SUCCESS;
}

uint64_t DequantSwigluQuantDskTiling::GetTilingKey() const {
  return tilingKey_;
}

ge::graphStatus DequantSwigluQuantDskTiling::GetWorkspaceSize() {
  workspaceSize_ = WORKSPACE_SIZE;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus DequantSwigluQuantDskTiling::PostTiling() {
  context_->SetTilingKey(GetTilingKey());
  context_->SetBlockDim(maxPreCore_);
  size_t* workspaces = context_->GetWorkspaceSizes(1);
  workspaces[0] = workspaceSize_;
  tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
  context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
  return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("DequantSwigluQuant", DequantSwigluQuantDskTiling, 0);

ge::graphStatus TilingForDequantSwigluQuant(gert::TilingContext* context) {
  return TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepareForDequantSwigluQuant(gert::TilingParseContext* context) {
  OP_LOGD(context, "TilingPrepare4DequantSwigluQuant enter.");
  auto compileInfo = context->GetCompiledInfo<DequantSwigluQuantCompileInfo>();
  OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
  auto platformInfo = context->GetPlatformInfo();
  OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
  compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
  OP_CHECK_IF((compileInfo->coreNum <= 0),
                  OP_LOGE(context->GetNodeName(), "Get core num failed, core num: %u",
                                                  static_cast<uint32_t>(compileInfo->coreNum)),
                  return ge::GRAPH_FAILED);

  uint64_t ubSize;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
  compileInfo->ubSize = ubSize;
  OP_CHECK_IF((compileInfo->ubSize <= 0),
                  OP_LOGE(context->GetNodeName(), "Get ub size failed, ub size: %u",
                                                  static_cast<uint32_t>(compileInfo->ubSize)),
                  return ge::GRAPH_FAILED);

  OP_LOGD(context, "TilingPrepare4DequantSwigluQuant exit.");
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DequantSwigluQuant)
    .Tiling(TilingForDequantSwigluQuant)
    .TilingParse<DequantSwigluQuantCompileInfo>(TilingPrepareForDequantSwigluQuant);

}  // namespace optiling
