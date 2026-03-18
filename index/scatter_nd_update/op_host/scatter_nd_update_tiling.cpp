/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file scatter_nd_update.cc
 * \brief
 */
#include "scatter_nd_update_tiling.h"
#include "scatter_nd_update_tiling_arch35.h"
#include "scatter_nd_update_tiling_910b.h"

namespace optiling {
#define ADD_VALUE_TO_STR(str, value) (str) = ((str) + #value + "=" + std::to_string(value) + ", ")

// shape is empty
const int64_t TILING_MODE_0 = 0;
// updateDataNum is 32b aligned, ub can store all updatesNum
const int64_t TILING_MODE_1 = 1;
// updateDataNum is 32b aligned, ub can't store all updatesNum
const int64_t TILING_MODE_2 = 2;
// updateDataNum isn't 32b aligned and less than 1 block
// ub can store all updatesNum
const int64_t TILING_MODE_3 = 3;
// updateDataNum isn't 32b aligned and less than 1 block
// ub can't store all updatesNum
const int64_t TILING_MODE_4 = 4;
// updateDataNum isn't 32b aligned and more than 1 block
const int64_t TILING_MODE_5 = 5;
// high perm branch
const int64_t TILING_MODE_6 = 6;
// updateDataNum is 16b aligned, ub can store all updatesNum
const int64_t TILING_MODE_7 = 7;
// div 0 check
const int64_t SHAPE_UPDATES_INDEX = 2;
const int64_t UNIT = 16;
const int64_t HP_CORENUM = 32;
const int64_t HP_DIVNUM = 3;
const gert::Shape VAR_HP_SHAPE({120000, 20, 2});
const gert::Shape INDICES_HP_SHAPE({120000, 20, 3});

struct ScatterNdUpdateTilingData {
  int64_t varOffset[7];
  int64_t tilingMode;
  int64_t indiceStep;
  int64_t coreNum;
  int64_t updatesDataNum;
  int64_t indicesLoopNum;
  int64_t indicesLastNum;
  int64_t updatesNum;
  int64_t updatesLoopNum;
  int64_t updatesLastNum;
  int64_t indicesLastDim;
  int64_t indicesFrontDim;
  int64_t indices_ub_num;
  int64_t vnchw_num;
  int64_t indices_ub_loop_num;
  int64_t vnchw_left;
  int64_t indices_gm_offset_left;
  int64_t vnchw_num_last;
  int64_t tiling_core_num;
  std::string ToString() {
    std::string res;
    for (size_t i = 0; i < sizeof(varOffset) / sizeof(varOffset[0]); i++) {
      ADD_VALUE_TO_STR(res, varOffset[i]);
    }
    ADD_VALUE_TO_STR(res, tilingMode);
    ADD_VALUE_TO_STR(res, indiceStep);
    ADD_VALUE_TO_STR(res, coreNum);
    ADD_VALUE_TO_STR(res, updatesDataNum);
    ADD_VALUE_TO_STR(res, indicesLoopNum);
    ADD_VALUE_TO_STR(res, indicesLastNum);
    ADD_VALUE_TO_STR(res, updatesNum);
    ADD_VALUE_TO_STR(res, updatesLoopNum);
    ADD_VALUE_TO_STR(res, updatesLastNum);
    ADD_VALUE_TO_STR(res, indicesLastDim);
    ADD_VALUE_TO_STR(res, indicesFrontDim);
    ADD_VALUE_TO_STR(res, indices_ub_num);
    ADD_VALUE_TO_STR(res, vnchw_num);
    ADD_VALUE_TO_STR(res, indices_ub_loop_num);
    ADD_VALUE_TO_STR(res, vnchw_left);
    ADD_VALUE_TO_STR(res, indices_gm_offset_left);
    ADD_VALUE_TO_STR(res, vnchw_num_last);
    ADD_VALUE_TO_STR(res, tiling_core_num);
    return res;
  }
};

static void InitRunningParams(ScatterNdUpdateTilingData* tilingdata) {
  tilingdata->tilingMode = TILING_MODE_1;
  tilingdata->indiceStep = 0;
  tilingdata->coreNum = 0;
  tilingdata->updatesDataNum = 0;
  tilingdata->indicesLoopNum = 0;
  tilingdata->indicesLastNum = 0;
  tilingdata->updatesNum = 0;
  tilingdata->updatesLoopNum = 0;
  tilingdata->updatesLastNum = 0;
  tilingdata->indices_ub_num = 0;
  tilingdata->vnchw_num = 0;
  tilingdata->indices_ub_loop_num = 0;
  tilingdata->vnchw_left = 0;
  tilingdata->indices_gm_offset_left = 0;
  tilingdata->vnchw_num_last = 0;
  tilingdata->tiling_core_num = 0;
}

void CalHPRuningParams(ScatterNdUpdateTilingData* tilingdata, const int64_t& indicesNum,
                       const ScatterNdUpdateCompileInfo* compile_info) {
  tilingdata->coreNum = HP_CORENUM;
  tilingdata->indices_ub_num = compile_info->ub_size / HP_DIVNUM / compile_info->indices_size;
  // nums of vnchw_unit_num can be stored in ub one time
  tilingdata->vnchw_num = tilingdata->indices_ub_num / (tilingdata->indicesLastDim * UNIT * UNIT);
  tilingdata->indices_ub_num = tilingdata->vnchw_num * (tilingdata->indicesLastDim * UNIT * UNIT);
  tilingdata->vnchw_left = indicesNum % (tilingdata->indicesLastDim * UNIT * UNIT);
  int64_t vnchw_unit_num = indicesNum / (tilingdata->indicesLastDim * UNIT * UNIT);
  tilingdata->indices_ub_loop_num = vnchw_unit_num / tilingdata->vnchw_num;
  tilingdata->vnchw_num_last = vnchw_unit_num % tilingdata->vnchw_num;
  if (tilingdata->vnchw_left > 0) {
    tilingdata->indices_gm_offset_left = indicesNum - (tilingdata->indicesLastDim * UNIT * UNIT);
  }
  tilingdata->updatesNum = 0;
  tilingdata->tilingMode = TILING_MODE_6;
}

bool CalRunningParams(const gert::TilingContext* context, ScatterNdUpdateTilingData* tilingdata,
		      const int64_t& indicesNum,
                      const int64_t& maxIndice, const bool& shape_support_hp) {
  constexpr int64_t ub_depart_two = 2;
  auto compile_info = reinterpret_cast<const ScatterNdUpdateCompileInfo*>(context->GetCompileInfo());
  OPS_CHECK_NULL_WITH_CONTEXT(context, compile_info);
  OP_TILING_CHECK(compile_info->ub_size <= 0,
                  VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "ub_size <= 0 is not support"), return false);
  OP_TILING_CHECK(compile_info->core_num <= 0,
                  VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "core_num <= 0 is not support"),
                  return false);
  OP_TILING_CHECK(compile_info->var_size <= 0,
                  VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "var_size <= 0 is not support"),
                  return false);
  OP_TILING_CHECK(compile_info->indices_size <= 0,
                  VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "indices_size <= 0 is not support"),
                  return false);

  tilingdata->tiling_core_num = compile_info->core_num;
  OP_LOGD(context->GetNodeName(), "set tiling core: %ld", tilingdata->tiling_core_num);

  int64_t varDataEachBlock = compile_info->block_size / compile_info->var_size;
  OP_LOGD(context->GetNodeName(), "block_size=%ld.", compile_info->block_size);
  OP_LOGD(context->GetNodeName(), "varSize=%ld.", compile_info->var_size);
  OP_LOGD(context->GetNodeName(), "op indicesNum=%ld.", indicesNum);
  OP_LOGD(context->GetNodeName(), "op updatesNum=%ld.", tilingdata->updatesNum);
  OP_LOGD(context->GetNodeName(), "op updateDataNum=%ld.", tilingdata->updatesDataNum);
  OP_LOGD(context->GetNodeName(), "op maxIndice=%ld.", maxIndice);

  if (shape_support_hp && compile_info->support_hp) {
    auto src_td = context->GetInputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, src_td);
    ge::DataType var_dtype = src_td->GetDataType();
    src_td = context->GetInputDesc(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context, src_td);
    ge::DataType indices_dtype = src_td->GetDataType();
    if (var_dtype == ge::DT_FLOAT && indices_dtype == ge::DT_INT32) {
      CalHPRuningParams(tilingdata, indicesNum, compile_info);
      return true;
    }
  }

  int64_t updateSizeByte = compile_info->var_size * tilingdata->updatesNum;
  int64_t halfUbSize = compile_info->ub_size / ub_depart_two;
  OP_TILING_CHECK(
      halfUbSize < compile_info->var_size,
      VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "halfUbSize less than var_size is not support"),
      return false);
  OP_TILING_CHECK(tilingdata->indicesLastDim == 0,
                  VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "indicesLastDim = 0 is not support"),
                  return false);
  OP_TILING_CHECK(tilingdata->indicesLastDim == 0,
                  VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "indicesLastDim = 0 is not support"),
                  return false);
  OP_TILING_CHECK(varDataEachBlock == 0,
                  VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "varDataEachBlock = 0 is not support"),
                  return false);
  int64_t halfUbIndicesNum = halfUbSize / compile_info->indices_size;
  OP_TILING_CHECK(halfUbIndicesNum == 0,
                  VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "halfUbIndicesNum = 0 is not support"),
                  return false);
  tilingdata->updatesLoopNum = tilingdata->updatesDataNum / (halfUbSize / compile_info->var_size);
  tilingdata->updatesLastNum = tilingdata->updatesDataNum % (halfUbSize / compile_info->var_size);
  tilingdata->indicesLoopNum =
      (indicesNum / tilingdata->indicesLastDim) / (halfUbIndicesNum / tilingdata->indicesLastDim);
  tilingdata->indicesLastNum =
      indicesNum -
      tilingdata->indicesLoopNum * (halfUbIndicesNum / tilingdata->indicesLastDim * tilingdata->indicesLastDim);

  if (tilingdata->updatesDataNum % varDataEachBlock == 0) {
    if (updateSizeByte <= halfUbSize) {
      tilingdata->tilingMode = TILING_MODE_1;
    } else if (updateSizeByte > halfUbSize && tilingdata->tiling_core_num == 1) {
 	    tilingdata->tilingMode = TILING_MODE_7;
    } else {
      tilingdata->tilingMode = TILING_MODE_2;
    }
  } else {
     if (tilingdata->updatesDataNum < varDataEachBlock || tilingdata->tiling_core_num == 1) {
      if (updateSizeByte <= halfUbSize) {
        tilingdata->tilingMode = TILING_MODE_3;
        tilingdata->updatesLoopNum = tilingdata->updatesNum / (halfUbSize / compile_info->var_size);
        tilingdata->updatesLastNum = tilingdata->updatesNum % (halfUbSize / compile_info->var_size);
      } else {
        tilingdata->tilingMode = TILING_MODE_4;
      }
    } else {
      tilingdata->tilingMode = TILING_MODE_5;
    }
  }

  if (tilingdata->updatesDataNum < varDataEachBlock || tilingdata->tiling_core_num == 1 ) {
    tilingdata->coreNum = 1;
  } else {
    tilingdata->indiceStep = ops::CeilDiv(maxIndice, compile_info->core_num);
    int64_t VarBlockNum = 32 / compile_info->var_size;
    tilingdata->indiceStep = ceil(float(tilingdata->indiceStep) / VarBlockNum) * VarBlockNum;
    tilingdata->coreNum = ops::CeilDiv(maxIndice, tilingdata->indiceStep);
  }
  return true;
}

bool CheckScatterNdUpdateTensorShape(const std::string& opType, const gert::Shape& var_shape,
                                     const gert::Shape& indices_shape, const gert::Shape& updates_shape,
                                     const gert::Shape& out_shape) {
  if (var_shape != out_shape) {
    VECTOR_INNER_ERR_REPORT_TILIING(opType, "the length of var must be same as the length of output.");
    return false;
  }

  if (indices_shape.GetDimNum() == 1 && indices_shape[0] == 1 &&
      var_shape.GetDimNum() == updates_shape.GetDimNum() + 1) {
    OP_LOGD(opType.c_str(), "Input indices is a scalar.");
  }

  return true;
}

static bool TIKTiling4ScatterNdUpdate(gert::TilingContext* context) {
  OP_LOGD(context->GetNodeName(), "TIKScatterNdUpdateTiling running begin");
  auto shape_var_input = context->GetInputShape(0);
  OPS_CHECK_NULL_WITH_CONTEXT(context, shape_var_input);
  const auto& var_shape = ops::EnsureNotScalar(shape_var_input->GetStorageShape());
  auto shape_indices_input = context->GetInputShape(1);
  OPS_CHECK_NULL_WITH_CONTEXT(context, shape_indices_input);
  const auto& indices_shape = ops::EnsureNotScalar(shape_indices_input->GetStorageShape());
  auto shape_updates_input_ = context->GetInputShape(SHAPE_UPDATES_INDEX);
  OPS_CHECK_NULL_WITH_CONTEXT(context, shape_updates_input_);
  const auto& updates_shape = ops::EnsureNotScalar(shape_updates_input_->GetStorageShape());
  auto shape_output = context->GetOutputShape(0);
  OPS_CHECK_NULL_WITH_CONTEXT(context, shape_output);
  const auto& out_shape = ops::EnsureNotScalar(shape_output->GetStorageShape());

  OP_LOGD(context->GetNodeName(), "Tiling4ScatterNdUpdate is running.");

  OP_TILING_CHECK(
      !CheckScatterNdUpdateTensorShape(context->GetNodeName(), var_shape, indices_shape, updates_shape, out_shape),
      VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "CheckScatterNdUpdateTensorShape failed!"), return false);

  bool shape_support_hp = (var_shape == VAR_HP_SHAPE) && (indices_shape == INDICES_HP_SHAPE);
  auto tilingdata = context->GetTilingData<ScatterNdUpdateTilingData>();
  OPS_CHECK_NULL_WITH_CONTEXT(context, tilingdata);
  InitRunningParams(tilingdata);
  int64_t indicesNum = indices_shape.GetShapeSize();
  tilingdata->updatesNum = updates_shape.GetShapeSize();
  int64_t var_num = var_shape.GetShapeSize();
  if (indicesNum == 0 || var_num == 0 || tilingdata->updatesNum == 0) {
    OP_LOGD(context->GetNodeName(), "shape is empty");
    tilingdata->coreNum = 1;
    tilingdata->tilingMode = TILING_MODE_0;
  } else {
    tilingdata->indicesLastDim = indices_shape.GetDim(indices_shape.GetDimNum() - 1);
    size_t K = tilingdata->indicesLastDim;
    int64_t updateDataNum = (var_shape.GetDimNum() > 1) ? GetPartShapeSize(var_shape, K, var_shape.GetDimNum()) : 1;
    int64_t maxIndice = var_shape.GetShapeSize();
    tilingdata->updatesDataNum = updateDataNum;
    tilingdata->indicesFrontDim = GetPartShapeSize(indices_shape, 0, indices_shape.GetDimNum() - 1);

    for (int64_t i = 0; i < tilingdata->indicesLastDim; i++) {
      tilingdata->varOffset[i] = GetPartShapeSize(var_shape, i + 1, var_shape.GetDimNum());
    }

    OP_TILING_CHECK(!CalRunningParams(context, tilingdata, indicesNum, maxIndice, shape_support_hp),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "CalRunningParams failed!"), return false);

    OP_LOGD(context->GetNodeName(), tilingdata.ToString().c_str());
  }
  context->SetBlockDim(tilingdata->coreNum);

  OP_LOGD(context->GetNodeName(), "set block dim: %u", context->GetBlockDim());
  OP_LOGD(context->GetNodeName(), "TIKTiling4ScatterNdUpdate run success.");

  return true;
}

bool DSLTiling4ScatterNdUpdate(gert::TilingContext* context, const ScatterNdUpdateCompileInfo* compile_info) {
  OP_LOGD(context->GetNodeName(), "ScatterNdUpdateDSLTiling running");
  OPS_CHECK_NULL_WITH_CONTEXT_RET(context, compile_info->dsl_compile_info, false);
  OpInfo scattermaxorrmin_info(compile_info->dsl_compile_info.get());
  OP_TILING_CHECK(!DoAutoTiling(context, &scattermaxorrmin_info),
                  VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "call DoAutoTiling failed"), return false);
  OP_LOGD("scattermaxorrmin", "scattermaxorrminDSLTiling end.");
  return true;
}

static ge::graphStatus Tiling4ScatterNdUpdate(gert::TilingContext* context) {
  OP_LOGD(context->GetNodeName(), "ScatterNdUpdateTiling running begin");
  auto compile_info = reinterpret_cast<const ScatterNdUpdateCompileInfo*>(context->GetCompileInfo());
  OPS_CHECK_NULL_WITH_CONTEXT(context, compile_info);

  if (compile_info->is_950) {
    OP_LOGD(context->GetNodeName(), "Tiling4ScatterNdAdd running ScatterNdUpdate tiling.");
    ScatterNdUpdateTiling tiling(context);
    return tiling.DoTiling();
  }

  if (compile_info->is_910b) {
    OP_LOGD(context, "Tiling for ScatterNdUpdate start.");
    ScatterNdUpdate910BTiling tilingOp(context);
    if (tilingOp.Init() != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "Tiling init fail");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context, "Tiling for ScatterNdUpdate end.");
    return tilingOp.SetKernelTiling();
  }

  if (compile_info->is_tik) {
    OP_TILING_CHECK(!TIKTiling4ScatterNdUpdate(context),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "call TIKTiling failed"),
                    return ge::GRAPH_FAILED);
  } else {
    OP_TILING_CHECK(!DSLTiling4ScatterNdUpdate(context, compile_info),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "call DSLTiling failed"),
                    return ge::GRAPH_FAILED);
  }
  OP_LOGD(context->GetNodeName(), "ScatterNdUpdateTiling running end");
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareScatterNdUpdateForAscendC(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Start init ScatterNdUpdate Tiling.");
    auto compile_info = GetCompileInfoPtr<ScatterNdUpdateCompileInfo>(context);
    OPS_CHECK_NULL_WITH_CONTEXT(context, compile_info);
    auto platformInfo = context->GetPlatformInfo();
    OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compile_info->core_num = ascendcPlatform.GetCoreNumAiv();
    OP_TILING_CHECK((compile_info->core_num <= 0),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "Failed to core num."),
                    return ge::GRAPH_FAILED);
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compile_info->ub_size = static_cast<int64_t>(ubSize);
    OP_TILING_CHECK((compile_info->ub_size <= 0),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "Failed to get ub size."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4ScatterNdUpdate(gert::TilingParseContext* context) {
  auto compile_info = GetCompileInfoPtr<ScatterNdUpdateCompileInfo>(context);
  OPS_CHECK_NULL_WITH_CONTEXT(context, compile_info);
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  auto socVersion = ascendcPlatform.GetSocVersion();
  compile_info->is_950 = IsRegbaseSocVersion(context);
  compile_info->is_910b = socVersion == platform_ascendc::SocVersion::ASCEND910B;
  if (compile_info->is_950 || compile_info->is_910b) {
    TilingPrepareScatterNdUpdateForAscendC(context);
    OP_LOGD(context->GetNodeName(), "AscendC TilingPrepare4ScatterNdUpdate success.");
    return ge::GRAPH_SUCCESS;
  }
  std::unique_ptr<nlohmann::json> parsed_object_cinfo = GetCompileInfoJson(context);
  OPS_CHECK_NULL_WITH_CONTEXT(context, parsed_object_cinfo);
  if (ReadCompileItem(*parsed_object_cinfo, "is_tik", compile_info->is_tik)) {
    const nlohmann::json& vars = (*parsed_object_cinfo)["vars"];
    OP_TILING_CHECK(vars.empty(), VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "get vars failed."),
                    return ge::GRAPH_FAILED);

    uint32_t core_num = 0;
    OP_TILING_CHECK(!GetTilingCoreNum(context, core_num),VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
                                                    "TilingPrepare4ScatterNdUpdate, get tiling core num failed"),
                    return ge::GRAPH_FAILED);
    compile_info->core_num = static_cast<int64_t>(core_num);

    OP_TILING_CHECK(!ReadCompileItem(vars, "block_size", compile_info->block_size),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "TilingPrepare4ScatterNdUpdate, get block_size error"),
        return ge::GRAPH_FAILED); 
    OP_TILING_CHECK(
        !ReadCompileItem(vars, "ub_size", compile_info->ub_size),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "TilingPrepare4ScatterNdUpdate, get ub_size error"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        !ReadCompileItem(vars, "var_size", compile_info->var_size),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "TilingPrepare4ScatterNdUpdate, get var_size error"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!ReadCompileItem(vars, "indices_size", compile_info->indices_size),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
                                                    "TilingPrepare4ScatterNdUpdate, get indices_size error"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        !ReadCompileItem(vars, "support_hp", compile_info->support_hp),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "TilingPrepare4ScatterNdUpdate, get support_hp error"),
        return ge::GRAPH_FAILED);
  } else {
    OP_LOGD(context->GetNodeName(), "will use scatter_nd_update AotoTiling");
    compile_info->dsl_compile_info = ParseAutoTiling(context, *parsed_object_cinfo);
    OP_TILING_CHECK(
        compile_info->dsl_compile_info == nullptr,
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "Createscatter_nd_updateTilingHandler failed"),
        return ge::GRAPH_FAILED);

    compile_info->is_tik = false;
  }

  return ge::GRAPH_SUCCESS;
}

// register tiling interface of the ScatterNdUpdate op.
IMPL_OP_OPTILING(ScatterNdUpdate)
    .Tiling(Tiling4ScatterNdUpdate)
    .TilingParse<ScatterNdUpdateCompileInfo>(TilingPrepare4ScatterNdUpdate);
}  // namespace optiling
