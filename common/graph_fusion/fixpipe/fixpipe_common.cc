/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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
 * \file fixpipe_common.cc
 * \brief fixpipe common
 */
#include "fixpipe/fixpipe_common.h"
#include "fixpipe/fixpipe_platform_adapter.h"
#include "common/inc/error_util.h"
#include "ge/ge_api.h"
#include "ge/fusion/pass/pass_fusion_base.h"
#include <map>
#include <queue>
#include <sstream>
#include <stack>
#include <string>
#include <unordered_set>
#include <vector>

namespace ge {
namespace fixpipe {
using std::queue;
using std::set;
using std::unordered_set;
namespace {
const std::string kFixpipeConfigKey = "Intrinsic_fix_pipe_";
const std::string kUnitListName = "unit_list";
const std::string kFuncList = "_func_list";
const std::string kDependUnits = "_depend_unit";
const std::string kClipRelu = "clip_relu";
constexpr char const *kCast = "Cast";
constexpr char const *kRelu = "Relu";
constexpr char const *kRelu6 = "Relu6";
constexpr char const *kTransData = "TransData";
constexpr uint32_t kMaxConfigMatchSize = 5;
constexpr uint32_t kTranConfigIndex = 3;
constexpr uint32_t kTranConfigSecondIndex = 4;
}
const std::string kPatternConv = "conv_pattern";
const std::string kPatternRelu = "relu_pattern";
const std::string kPatternQuant = "quant_pattern";
const std::string kConv2DBackpropInputD = "Conv2DBackpropInputD";
const std::string kConv2DBackpropFilterD = "Conv2DBackpropFilterD";
const std::string kConv3D = "Conv3D";
const std::string kConv3DBackpropInputD = "Conv3DBackpropInputD";
const std::string kConv3DTransposeD = "Conv3DTransposeD";
const std::string kDepthwiseConv2D = "DepthwiseConv2D";
const std::string kMatMul = "MatMul";
const std::string kMatMulV2 = "MatMulV2";
const std::string kMatMulV3 = "MatMulV3";
const std::string kBatchMatMulV2 = "BatchMatMulV2";
const std::string kBatchMatMulV3 = "BatchMatMulV3";
const std::string kDepthwiseConv2DBackpropFilterD = "DepthwiseConv2DBackpropFilterD";
const std::string kDepthwiseConv2DBackpropInputD = "DepthwiseConv2DBackpropInputD";
const std::string kMerge = "Merge";
const std::string kAscendDequant = "AscendDequant";
const std::string kAscendQuant = "AscendQuant";
const std::string kAscendAntiQuant = "AscendAntiQuant";
const std::string kAdd = "Add";
const std::string kSub = "Sub";
const std::string kLeakyRelu = "LeakyRelu";
const std::string kPRelu = "PRelu";
const std::string kSigmoid = "Sigmoid";
const std::string kElu = "Elu";
const std::string kTanh = "Tanh";
const std::string kFixPipe = "FixPipe";
const std::string kFusionOpList = "fusion_op_list";
const std::string kUnitList = "unit_list";
const std::string kEltwiseMode = "eltwise_mode";
const std::string kCubeUnit = "CUBE_UNIT";
const std::string kPreConv = "pre_conv";
const std::string kPreAct = "pre_act";
const std::string kPostEltwise = "post_eltwise";
const std::string kPostAct = "post_act";
const std::string kPostQuant = "post_quant";
const std::string kPostTransform = "post_transform";
const std::string kAttrScale = "scalarattr";
const std::string kAttrNeedJudgeDtype = "_need_judge_dtype";
const std::string kAttrEltwiseMode = "mode";
const std::string kAttrFakeCubeNode = "_fake_cube_node";

const std::string CONV2D = "Conv2D";
const std::string DECONVOLUTION = "Deconvolution";
const std::string MATMULV2OP = "MatMulV2";
const std::string DEPTHWISECONV2D = "DepthwiseConv2D";
const std::string kFullyConnection = "FullyConnection";
const std::string kConv2DTranspose = "Conv2DTranspose";
const std::string kConv2DTransposeD = "Conv2DTransposeD";
const std::string kBatchMatMul = "BatchMatMul";
const std::string kConv2DCompress = "Conv2DCompress";
const std::string kFullyConnectionCompress = "FullyConnectionCompress";
const std::string kMatMulV2Compress = "MatMulV2Compress";
const std::string kConv2DTransposeDCompress = "Conv2DTransposeDCompress";
const std::string kBatchMatMulCompress = "BatchMatMulCompress";
const std::string CAST = "Cast";
const std::string TRANSDATA = "TransData";
const std::string CONSTANT = "Const";
const std::string RELU = "Relu";
const std::string RELU6 = "Relu6";
const std::string LEAKY_RELU = "LeakyRelu";
const std::string ASCEND_QUANT = "AscendQuant";
const std::string ASCEND_DEQUANT = "AscendDequant";
const std::string kAscendRequant = "AscendRequant";
const std::string kInfNan = "INF_NAN";
const std::string SWITCH = "Switch";
const std::string ATTR_NEGATIVE_SLOPE = "negative_slope";
const std::string ELTWISE = "Eltwise";
const std::string kSupportFixPipeAbility = "support_fixpipe_ability";
const std::string kNotSupportFixpipeFusion = "_not_support_fixpipe_fusion";
const std::string TRANSDATA_INPUT_NAME = "src";
const std::string TRANSDATA_OUTPUT_NAME = "dst";
const std::string UNSQUEEZE_V2_INPUT_NAME = "x";
const std::string UNSQUEEZE_V2_OUTPUT_NAME = "y";
const std::string ATTR_NAME_SRC_FORMAT = "src_format";
const std::string ATTR_NAME_DST_FORMAT = "dst_format";
const std::string UNSQUEEZE_V2 = "UnsqueezeV2";
const std::string AXIS_ATTR_NAME = "axis";

const size_t kFixpipeNodeLimited = 2;
const size_t kPassMinSize = 2;
const size_t kMaxOpNmaLen = 512U;
const uint32_t kPassFlag = 2;
const uint32_t kMaxDepth = 7;
const uint32_t kEltMaxDepth = 3;
const int64_t SHAPE_NUMBER_16 = 16;
const float kRelu6Value = 6.0;
const std::vector<std::string> kSupportFixpipeCubeTypeVec = {kDepthwiseConv2D,
                                                              CONV2D,
                                                              kConv3D,
                                                              kMatMul,
                                                              kMatMulV2,
                                                              kMatMulV3,
                                                              kConv2DBackpropInputD,
                                                              DECONVOLUTION,
                                                              kConv2DTransposeD,
                                                              kConv2DTranspose,
                                                              kConv2DBackpropFilterD,
                                                              kConv3DTransposeD,
                                                              kConv3DBackpropInputD,
                                                              kBatchMatMul,
                                                              kBatchMatMulV2,
                                                              kBatchMatMulV3,
                                                              kFullyConnection,
                                                              kDepthwiseConv2DBackpropFilterD,
                                                              kDepthwiseConv2DBackpropInputD,
                                                              kMerge};
const std::unordered_set<std::string> kSupportMultipleOutputCubeSet = {CONV2D,
                                                                        kDepthwiseConv2D};
const std::unordered_set<std::string> kMatMulSet = {kMatMul,
                                                     kMatMulV2,
                                                     kMatMulV3,
                                                     kBatchMatMul,
                                                     kBatchMatMulV2};
const std::unordered_set<std::string> kAtomicWriteCubeSet = {kConv2DBackpropFilterD,
                                                              kDepthwiseConv2DBackpropFilterD};
const std::unordered_set<std::string> kCandidateReluTypes = {kPRelu,
                                                              RELU6,
                                                              LEAKY_RELU,
                                                              RELU};
const std::unordered_set<ge::Format> kMatmulNotSupportFixpipeFormatSet = {ge::FORMAT_ND,
                                                                           ge::FORMAT_NCHW,
                                                                           ge::FORMAT_NHWC,
                                                                           ge::FORMAT_HWCN,
                                                                           ge::FORMAT_NCDHW};
const std::unordered_set<std::string> CUBE_ABLE_COMPRESS_SET = {CONV2D,
                                                                 kMatMulV2,
                                                                 kFullyConnection,
                                                                 kConv2DTransposeD};
const unordered_set<std::string> kCubeCompressOpList = {kConv2DCompress,
                                                         kFullyConnectionCompress,
                                                         kMatMulV2Compress,
                                                         kConv2DTransposeDCompress,
                                                         kBatchMatMulCompress};
const std::map<std::string, std::string> kFixpipeInstruction2OpTypeMap{{"requant", kAscendRequant},
                                                                        {"quant", kAscendQuant},
                                                                        {"dequant", kAscendDequant},
                                                                        {"cast", kCast},
                                                                        {"add", kAdd},
                                                                        {"nz2nd", kTransData},
                                                                        {"anti_sub", kAscendAntiQuant},
                                                                        {"anti_add", kAscendAntiQuant},
                                                                        {"sub", kSub},
                                                                        {"normal_relu", kRelu},
                                                                        {"scalar_relu", kLeakyRelu},
                                                                        {"vector_relu", kPRelu},
                                                                        {"clip_relu", kRelu6},
                                                                        {"sigmoid", kSigmoid},
                                                                        {"elu", kElu},
                                                                        {"tanh", kTanh}};
const std::array<FixpipeAbilityAttr,
    static_cast<size_t>(FixpipeAbilityType::FixpipeAbilityTypeBottom)> kFixpipeAbilityAttrs {
        kSupportPostEltwiseBroadcast, kSupportMultipleOutput, kUseGmAtomicAdd, kNodeCantAccess
};

const std::vector<std::string> kSupportFixpipeUtilFuncCubeTypeVec = {CONV2D};

FixPipeUnit::~FixPipeUnit() {
  dependunits_.clear();
  dependunitsindex_.clear();
  opnodes_.clear();
}

FixPipeNodeInfo::~FixPipeNodeInfo() {
  node_tofixpipelist_.clear();
}

ge::DataType FixpipeComm::TransferString(const std::string &configstr) {
  if (configstr == "s4") {
    return ge::DT_INT4;
  } else if (configstr == "s8") {
    return ge::DT_INT8;
  } else if (configstr == "s16") {
    return ge::DT_INT16;
  } else if (configstr == "s32") {
    return ge::DT_INT32;
  } else if (configstr == "s64") {
    return ge::DT_INT64;
  } else if (configstr == "u8") {
    return ge::DT_UINT8;
  } else if (configstr == "u16") {
    return ge::DT_UINT16;
  } else if (configstr == "u32") {
    return ge::DT_UINT32;
  } else if (configstr == "u64") {
    return ge::DT_UINT64;
  } else if (configstr == "f16") {
    return ge::DT_FLOAT16;
  } else if (configstr == "bf16") {
    return ge::DT_BF16;
  } else if (configstr == "f32") {
    return ge::DT_FLOAT;
  }
  return ge::DT_UNDEFINED;
}

CONFIGDTYPE FixpipeComm::TransFerConfig2Dtype(const std::string &configstr) {
  CONFIGDTYPE ret;
  ret.has_output_dtype = false;
  ret.input_dtype = ge::DT_UNDEFINED;
  ret.output_dtype = ge::DT_UNDEFINED;
  if (configstr.size() >= kMaxConfigMatchSize) {
    std::string tmpsubstr = configstr.substr(0, kTranConfigIndex);
    if (tmpsubstr == "f32" || tmpsubstr == "f16" || tmpsubstr == "s32") {
      if (configstr.at(kTranConfigIndex) == '2') {
        std::string secondstr = configstr.substr(kTranConfigSecondIndex);
        ret.has_output_dtype = true;
        ret.input_dtype = TranFerString(tmpsubstr);
        ret.output_dtype = TranFerString(secondstr);
      } else {
        ret.input_dtype = TranFerString(tmpsubstr);
      }
    }
  } else {
    ret.input_dtype = TranFerString(configstr);
  }
  return ret;
}

bool FixpipeComm::ReadPlatFormConfig(const bool &skip_trans, std::vector<std::string> &unit_list,
    std::map<std::string, std::vector<std::string>> &depends_list,
    std::map<std::string, std::map<std::string, std::vector<CONFIGDTYPE>>> &fixpipe_map) {
  auto &platform_adapter = PlatformAdapter::Instance();
  auto optional_infos = platform_adapter.GetOptionalInfos();
  if (optional_infos == nullptr) {
    OPS_LOG_W("Fixpipe", "Fail to get platform info without soc version.");
    return false;
  }
  std::map<std::string, std::vector<std::string>> input_map = optional_infos->GetFixPipeDtypeMap();
  for (auto &iter : input_map[kFixpipeConfigKey + kUnitListName]) {
    if (skip_trans && iter == kPostTransform) {
      continue;
    }
    std::vector<std::string> &oplist = input_map[kFixpipeConfigKey + iter + kFuncList];
    std::map<std::string, std::vector<CONFIGDTYPE>> outputinnermap;
    for (auto &opname : oplist) {
      if (opname == kClipRelu) {
        std::string satuate_mode;
        ge::graphStatus status = ge::GetContext().GetOption("ge.satuateMode", satuate_mode);
        OPS_LOG_D("Fixpipe", "The option value[ge.satuateMode] in ge context is %s.", satuate_mode.c_str());
        if (status == ge::GRAPH_SUCCESS && satuate_mode == kInfNan) {
          continue;
        }
      }
      std::string outstring;
      auto item = kFixpipeInstruction2OpTypeMap.find(opname);
      if (item != kFixpipeInstruction2OpTypeMap.end()) {
        outstring = item->second;
      }
      vector<std::string> &dtypelist = input_map[kFixpipeConfigKey + iter + "_" + opname];
      std::vector<CONFIGDTYPE> outputsinner;
      for (auto &dtype : dtypelist) {
        CONFIGDTYPE dtypestr = TransFerConfig2Dtype(dtype);
        outputsinner.push_back(dtypestr);
      }
      outputinnermap.emplace(make_pair(outstring, outputsinner));
    }
    std::vector<std::string> &depends_units = input_map[kFixpipeConfigKey + iter + kDependUnits];
    depends_list.emplace(make_pair(iter, depends_units));
    fixpipe_map.emplace(make_pair(iter, outputinnermap));
    unit_list.push_back(iter);
  }
  return true;
}

ge::Status FixpipeComm::CheckPeerOutNode(const ge::GNode &vectornode, const uint32_t &input_index) {
  OPS_LOG_D("Fixpipe", "name = %s type = %s index = %d", vectornode.GetName().c_str(), vectornode.GetType().c_str(), input_index);
  if (vectornode.GetOpDesc()->MutableInputDesc(input_index) == nullptr) {
    OPS_LOG_D("Fixpipe", "MutableInputDesc() = null");
    return ge::GRAPH_FAILED;
  }
  if (vectornode.GetInDataAnchor(input_index) == nullptr) {
    OPS_LOG_D("Fixpipe", "GetInDataAnchor() = null");
    return ge::GRAPH_FAILED;
  }
  if (vectornode.GetInDataAnchor(input_index)->GetPeerOutAnchor() == nullptr) {
    OPS_LOG_D("Fixpipe", "GetPeerOutAnchor() = null");
    return ge::GRAPH_FAILED;
  }
  if (vectornode.GetInDataAnchor(input_index)->GetPeerOutAnchor()->GetOwnerNode() == nullptr) {
    OPS_LOG_D("Fixpipe", "GetOwnerNode() = null");
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

ge::GNode FixpipeComm::GetConstNode(const ge::GNode &vectornode, uint32_t &depth) {
  if (vectornode == nullptr) {
    return nullptr;
  }
  OPS_LOG_D("Fixpipe", "name = %s type = %s depth = %d", vectornode.GetName().c_str(), vectornode.GetType().c_str(), depth);
  if (depth >= kMaxDepth) {
    return nullptr;
  }
  if (vectornode.GetType() == CONSTANT) {
    OPS_LOG_D("Fixpipe", "name = %s type = %s is constant", vectornode.GetName().c_str(), vectornode.GetType().c_str());
    return vectornode;
  } else {
    if (CheckPeerOutNode(vectornode, 0) == ge::GRAPH_SUCCESS) {
      depth++;
      auto node = vectornode.GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode();
      OPS_LOG_D("Fixpipe", "name = %s type = %s depth = %d", node.GetName().c_str(), node.GetType().c_str(), depth);
      return GetConstNode(node, depth);
    }
    return nullptr;
  }
}

ge::GNode FixpipeComm::GetConstNode(const ge::GNode &vectornode) {
  if (CheckPeerOutNode(vectornode, 1) != ge::GRAPH_SUCCESS) {
    return nullptr;
  }
  auto input_node = vectornode.GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode();
  if (input_node.GetType() == CONSTANT) {
    return input_node;
  }
  uint32_t depth = 0;
  return GetConstNode(input_node, depth);
}

template <typename T>
bool FixpipeComm::JudgedataImpl(uint8_t *data, const size_t &data_size) {
  T *shape_data = const_cast<T *>(reinterpret_cast<const T *>(data));
  for (size_t i = 0; i < static_cast<size_t>(data_size / sizeof(T)); i++) {
    if (shape_data[i] < 0) {
      OPS_LOG_D("Fixpipe", "shape_data = %f", static_cast<float>(shape_data[i]));
      return false;
    }
  }
  return true;
}

bool FixpipeComm::JudegedataUInt64(uint8_t *data, const size_t &data_size) {
  uint64_t *shape_data = const_cast<uint64_t *>(reinterpret_cast<const uint64_t *>(data));
  for (size_t i = 0; i < static_cast<size_t>(data_size / sizeof(uint64_t)); i++) {
    uint32_t scale_deq = GET_DEQUANT_SCALE_DEQ(shape_data[i]);
    float scale = 0;
    if (memcpy_s(&scale, sizeof(scale), &scale_deq, sizeof(uint32_t)) != 0) {
      return false;
    }
    if (scale < 0) {
      return false;
    }
  }
  return true;
}

bool FixpipeComm::JudgedataFp16(uint8_t *data, const size_t &data_size) {
  ge::fp16_t *shape_data = const_cast<ge::fp16_t *>(reinterpret_cast<const ge::fp16_t *>(data));
  for (size_t i = 0; i < (data_size / sizeof(int16_t)); i++) {
    if (shape_data[i].ToInt16() < 0) {
      return false;
    }
  }
  return true;
}

bool FixpipeComm::Judgedata(uint8_t *data, const size_t &data_size, const ge::DataType &data_type) {
  if (data == nullptr || data_size == 0) {
    return false;
  }
  if (data_type == ge::DT_UINT64) {
    return JudegedataUInt64(data, data_size);
  } else if (data_type == ge::DT_FLOAT16) {
    return JudgedataFp16(data, data_size);
  } else {
    switch (data_type) {
      case ge::DT_INT32:
        return JudgedataImpl<int32_t>(data, data_size);
      case ge::DT_FLOAT:
        return JudgedataImpl<float>(data, data_size);
      case ge::DT_DOUBLE:
        return JudgedataImpl<double>(data, data_size);
      case ge::DT_INT8:
        return JudgedataImpl<int8_t>(data, data_size);
      case ge::DT_INT16:
        return JudgedataImpl<int16_t>(data, data_size);
      case ge::DT_BOOL:
        return JudgedataImpl<int8_t>(data, data_size);
      case ge::DT_UINT8:
      case ge::DT_UINT16:
      case ge::DT_UINT32:
        return true;
      default:
        return false;
    }
  }
}

bool FixpipeComm::CheckConstValueData(const ge::GNode &vectornode) {
  auto const_node = GetConstNode(vectornode);
  if (const_node == nullptr) {
    OPS_LOG_D("Fixpipe", "Node[%s, %s] does not have const input.", vectornode.GetName().c_str(), vectornode.GetType().c_str());
    return false;
  }
  ge::GeTensorDescPtr cur_tensor_desc = const_node.GetOpDesc()->MutableOutputDesc(0);
  ge::GeTensorPtr weight_value = nullptr;
  try {
    weight_value = std::make_shared<ge::GeTensor>();
  } catch (...) {
    return false;
  }
  (void)const_node.GetAttr(ge::ATTR_NAME_WEIGHTS, weight_value);
  auto datatype = cur_tensor_desc->GetDataType();
  OPS_LOG_D("Fixpipe", "datatype = %d", static_cast<uint32_t>(datatype));
  return Judgedata(const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(weight_value->GetData().data())),
                   weight_value->GetData().size(), datatype);
}

bool FixpipeComm::CheckIsInVector(const std::vector<FixPipeNodeInfo> &m_opnodes, const uint32_t &index) {
  if (m_opnodes.size() == 0) {
    return false;
  }
  if (index <= (m_opnodes.size() - 1)) {
    return true;
  }
  return false;
}

ge::GNode FixpipeComm::GetMergeNodeByCube(const ge::GNode &node_ptr) {
  ge::GNode merge_node = GetMergeNode(node_ptr);
  if (merge_node == nullptr) {
    return nullptr;
  }
  if (!CheckMergeInput(merge_node)) {
    return nullptr;
  }
  return merge_node;
}

ge::GNode FixpipeComm::GetMergeNode(const ge::GNode &node_ptr) {
  for (const auto &out_data : node_ptr.GetOutDataNodesAndPortIndexs()) {
    auto out_node = out_data.first;
    if (out_node.GetType() == kMerge) {
      return out_node;
    }
  }
  return nullptr;
}

bool FixpipeComm::CheckMergeInput(const ge::GNode &merge_node) {
  if (CheckPeerOutNode(merge_node, 0) != ge::GRAPH_SUCCESS) {
    OPS_LOG_D("Fixpipe", "name = %s type = %s hast input 0node ", merge_node.GetName().c_str(), merge_node.GetType().c_str());
    return false;
  }
  if (CheckPeerOutNode(merge_node, 1) != ge::GRAPH_SUCCESS) {
    OPS_LOG_D("Fixpipe", "name = %s type = %s hast input 1 node", merge_node.GetName().c_str(), merge_node.GetType().c_str());
    return false;
  }
  ge::GNode inputnode0 = merge_node.GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode();
  ge::GNode inputnode1 = merge_node.GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode();
  if (CUBE_ABLE_COMPRESS_SET.count(inputnode0.GetType()) == 0 &&
      kCubeCompressOpList.count(inputnode0.GetType()) == 0) {
    return false;
  }
  if (CUBE_ABLE_COMPRESS_SET.count(inputnode1.GetType()) == 0 &&
      kCubeCompressOpList.count(inputnode1.GetType()) == 0) {
    return false;
  }
  OPS_LOG_D("Fixpipe", "GetFixpipeCubeType cube canbe replace name = %s type = %s",
           merge_node.GetName().c_str(), merge_node.GetType().c_str());
  return true;
}

FixpipeCubeType FixpipeComm::GetFixpipeCubeType(const ge::GNode &node_ptr) {
  bool fake_cube = false;
  (void)node_ptr.GetAttr(kAttrFakeCubeNode, fake_cube);
  if (fake_cube) {
    return FixpipeCubeType::Cube;
  }
  auto iter = std::find(kSupportFixpipeCubeTypeVec.begin(), kSupportFixpipeCubeTypeVec.end(), node_ptr.GetType());
  if (iter == kSupportFixpipeCubeTypeVec.end()) {
    OPS_LOG_D("Fixpipe", "GetFixpipeCubeType isn't node name = %s type = %s", node_ptr.GetName().c_str(), node_ptr.GetType().c_str());
    return FixpipeCubeType::NotCube;
  }
  auto merge_node = GetMergeNodeByCube(node_ptr);
  if (merge_node == nullptr) {
    return FixpipeCubeType::Cube;
  }
  return FixpipeCubeType::CubeMerge;
}

bool FixpipeComm::IsEltwiseNode(const ge::GNode &node) {
  const std::string op_type = node.GetType();
  if (op_type == ELTWISE || op_type == kAdd || op_type == kSub) {
    return true;
  }
  return false;
}

bool FixpipeComm::CheckCycle(const ge::GNode &cur_node, const std::vector<ge::GNode> &all_nodes,
                const std::shared_ptr<CycleDetector> &cycle_detector) {
  for (auto &node : all_nodes) {
    if (node == cur_node) {
      continue;
    } else {
      if (cycle_detector->IsConnected(node, cur_node)) {
        return true;
      }
    }
  }
  return false;
}

bool FixpipeComm::CheckEltwiseCycleExist(const ge::GNode &cur_node,
                            const std::shared_ptr<CycleDetector> &cycle_detector) {
  if (cur_node.GetOutDataNodesSize() > 1) {
    if (!PlatformAdapter::Instance().IsFixpipeSupportMultiOutput()) {
      return true;
    }
    std::vector<ge::GNode> out_nodes;
    for (const auto &out_data : cur_node.GetOutDataNodesAndPortIndexs()) {
      out_nodes.push_back(out_data.first);
    }
    for (auto &out_node : out_nodes) {
      if (IsEltwiseNode(out_node) && CheckCycle(out_node, out_nodes, cycle_detector)) {
        return true;
      }
    }
  }
  return false;
}

void FixpipeComm::SetFixpipeAbilityAttr(const ge::OpDescPtr &op_desc, const FixpipeAbilityType &fixpipe_ability_type) {
  FixpipeAbilityAttr fixpipe_ability_attr = kNoFixpipeAbility;
  (void)op_desc->GetAttr(kSupportFixPipeAbility, fixpipe_ability_attr);
  fixpipe_ability_attr = fixpipe_ability_attr | kFixpipeAbilityAttrs[static_cast<size_t>(fixpipe_ability_type)];
  (void)op_desc->SetAttr(kSupportFixPipeAbility, fixpipe_ability_attr);
}

void FixpipeComm::UnSetFixpipeAbilityAttr(const ge::OpDescPtr &op_desc,
                                          const FixpipeAbilityType &fixpipe_ability_type) {
  FixpipeAbilityAttr fixpipe_ability_attr = kNoFixpipeAbility;
  (void)op_desc->GetAttr(kSupportFixPipeAbility, fixpipe_ability_attr);
  fixpipe_ability_attr = fixpipe_ability_attr & (~(1 << static_cast<size_t>(fixpipe_ability_type)));
  (void)op_desc->SetAttr(kSupportFixPipeAbility, fixpipe_ability_attr);
}

bool FixpipeComm::CheckFixpipeAbilityAttr(const ge::OpDescPtr &op_desc,
                                          const FixpipeAbilityType &fixpipe_ability_type) {
  FixpipeAbilityAttr fixpipe_ability_attr = kNoFixpipeAbility;
  (void)op_desc->GetAttr(kSupportFixPipeAbility, fixpipe_ability_attr);
  return ((fixpipe_ability_attr >> static_cast<size_t>(fixpipe_ability_type)) & 1) == 1;
}

bool FixpipeComm::RemoveAnchor(const ge::AnchorPtr &outputanchor, const ge::AnchorPtr &inputanchor) {
  if (outputanchor == nullptr || inputanchor == nullptr) {
    return false;
  }
  if (outputanchor->IsLinkedWith(inputanchor)) {
    ge::GraphUtils::RemoveEdge(outputanchor, inputanchor);
    return true;
  }
  return false;
}

bool FixpipeComm::HasEdge(const ge::AnchorPtr &outputanchor, const ge::AnchorPtr &inputanchor) {
  if (outputanchor == nullptr || inputanchor == nullptr) {
    return false;
  }
  if (outputanchor->IsLinkedWith(inputanchor)) {
    return true;
  }
  return false;
}

bool FixpipeComm::AddEdges(const ge::AnchorPtr &outputanchor, const ge::AnchorPtr &inputanchor,
                           const ge::GNode output, const ge::GNode input) {
  if (outputanchor == nullptr || inputanchor == nullptr) {
    return false;
  }
  if (ge::GraphUtils::AddEdge(outputanchor, inputanchor) != ge::GRAPH_SUCCESS) {
    REPORT_INNER_ERROR("E19999", "[GraphOpt][FixpipePss][AddEdges] Fail to add data edge between src node[%s] and dst node[%s].",
                       output.GetName().c_str(), input.GetName().c_str());
    return false;
  }
  return true;
}

std::string FixpipeComm::GetStrByDataTypeVec(const std::vector<ge::DataType>& data_type_vec) {
  std::string result;
  size_t size = data_type_vec.size();
  for (size_t i = 0; i < size; ++i) {
    std::string data_type = ge::TypeUtils::DataTypeToSerialString(data_type_vec[i]);
    result += data_type;
    if (i != size - 1) {
      result += ",";
    }
  }
  return result;
}

ge::Status FixpipeComm::GetConv2DReluSwapForbiddenFlag(const ge::GNode head_node) {
  bool supportOut2L1Dn2Nz = false;
  if (!FixpipeComm::GetSupportDN2NZSoc(supportOut2L1Dn2Nz)) {
    return ge::GRAPH_NOT_CHANGED;
  }

  bool isConv2DFlag = FixpipeComm::GetConv2DOpType(head_node);
  if (supportOut2L1Dn2Nz && isConv2DFlag) {
    return ge::GRAPH_SUCCESS;
  }
  return ge::GRAPH_FAILED;
}

bool FixpipeComm::GetSupportDN2NZSoc(bool &support) {
  auto &platform_adapter = PlatformAdapter::Instance();
  auto optional_infos = platform_adapter.GetOptionalInfos();
  if (optional_infos == nullptr) {
    OPS_LOG_D("Fixpipe", "Can't get platformInfo.");
    return false;
  }
  support = optional_infos->GetSupportDN2NZ();
  return true;
}

bool FixpipeComm::GetConv2DOpType(const ge::GNode head_node) {
  if (head_node.GetType() != CONV2D) {
    return false;
  }
  return true;
}

ge::Status FixpipeComm::GetFixpipeUtilFuncSupportFlag(const ge::GNode head_node) {
  bool supportOut2L1Dn2Nz = false;
  if (!FixpipeComm::GetSupportDN2NZSoc(supportOut2L1Dn2Nz)) {
    return ge::GRAPH_NOT_CHANGED;
  }
  if (!supportOut2L1Dn2Nz) {
    return ge::GRAPH_SUCCESS;
  }

  bool isInFixpipeUtilFuncOpWhiteListFlag = false;
  auto iter = std::find(kSupportFixpipeUtilFuncCubeTypeVec.begin(), kSupportFixpipeUtilFuncCubeTypeVec.end(),
                        head_node.GetType());
  if (iter != kSupportFixpipeUtilFuncCubeTypeVec.end()) {
    OPS_LOG_D("Fixpipe", "Op in SupportFixpipeUtilFuncCubeTypeVec is node name = %s type = %s",
            head_node.GetName().c_str(), head_node.GetType().c_str());
    isInFixpipeUtilFuncOpWhiteListFlag = true;
  }
  if (!isInFixpipeUtilFuncOpWhiteListFlag) {
    return ge::GRAPH_NOT_CHANGED;
  }
  return ge::GRAPH_SUCCESS;
}
}  // namespace fixpipe
}  // namespace ge
