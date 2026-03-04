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
 * \file fixpipe_common.h
 * \brief fixpipe common
 */

#ifndef GE_FIXPIPE_FIXPIPE_COMMON_H_
#define GE_FIXPIPE_FIXPIPE_COMMON_H_
#include <array>
#include <cstdint>
#include <map>
#include <queue>
#include <stack>
#include <string>
#include <unordered_set>
#include <vector>

#include "ge/ge_api.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "platform/platform_info.h"
#include "platform/platform_info_def.h"
#include "platform/platform_infos_def.h"
#include "platform/soc_spec.h"
#include "fixpipe/fixpipe_platform_adapter.h"
#include "common/inc/error_util.h"

namespace ge {
namespace fixpipe {
using std::queue;
using std::set;
using std::unordered_set;
extern const std::string kFixpipePassName;
extern const std::string kPatternConv;
extern const std::string kPatternRelu;
extern const std::string kPatternQuant;
extern const std::string kConv2DBackpropInputD;
extern const std::string kConv2DBackpropFilterD;
extern const std::string kConv3D;
extern const std::string kConv3DBackpropInputD;
extern const std::string kConv3DTransposeD;
extern const std::string kDepthwiseConv2D;
extern const std::string kMatMul;
extern const std::string kMatMulV2;
extern const std::string kBatchMatMulV2;
extern const std::string kDepthwiseConv2DBackpropFilterD;
extern const std::string kDepthwiseConv2DBackpropInputD;
extern const std::string kMerge;
extern const std::string kAscendDequant;
extern const std::string kAscendQuant;
extern const std::string kAscendAntiQuant;
extern const std::string kAdd;
extern const std::string kSub;
extern const std::string kLeakyRelu;
extern const std::string kPRelu;
extern const std::string kSigmoid;
extern const std::string kElu;
extern const std::string kTanh;
extern const std::string kFixPipe;
extern const std::string kFusionOpList;
extern const std::string kUnitList;
extern const std::string kEltwiseMode;
extern const std::string kCubeUnit;
extern const std::string kPreConv;
extern const std::string kRreAct;
extern const std::string kPostEltwise;
extern const std::string kPostAct;
extern const std::string kPostQuant;
extern const std::string kPostTransform;
extern const std::string kAttrScale;
extern const std::string kAttrNeedJudgeDtype;
extern const std::string kAttrEltwiseMode;
extern const std::string kAttrFakeCubeNode;

extern const std::string CONV2D;
extern const std::string DECONVOLUTION;
extern const std::string MATMULV2OP;
extern const std::string DEPTHWISECONV2D;
extern const std::string kFullyConnection;
extern const std::string kConv2DTranspose;
extern const std::string kConv2DTransposeD;
extern const std::string kBatchMatMul;
extern const std::string kConv2DCompress;
extern const std::string kFullyConnectionCompress;
extern const std::string kMatMulV2Compress;
extern const std::string kConv2DTransposeDCompress;
extern const std::string kBatchMatMulCompress;
extern const std::string CAST;
extern const std::string TRANSDATA;
extern const std::string CONSTANT;
extern const std::string RELU;
extern const std::string RELU6;
extern const std::string LEAKY_RELU;
extern const std::string ASCEND_QUANT;
extern const std::string ASCEND_DEQUANT;
extern const std::string kAscendRequant;
extern const std::string kInfNan;
extern const std::string SWITCH;
extern const std::string ATTR_NEGATIVE_SLOPE;
extern const std::string ELTWISE;
extern const std::string kSupportFixPipeAbility;
extern const std::string kNotSupportFixpipeFusion;
extern const std::string TRANSDATA_INPUT_NAME;
extern const std::string TRANSDATA_OUTPUT_NAME;
extern const std::string UNSQUEEZE_V2_INPUT_NAME;
extern const std::string UNSQUEEZE_V2_OUTPUT_NAME;
extern const std::string ATTR_NAME_SRC_FORMAT;
extern const std::string ATTR_NAME_DST_FORMAT;
extern const std::string UNSQUEEZE_V2;
extern const std::string AXIS_ATTR_NAME;
extern const size_t kFixpipeNodeLimited;
extern const size_t kPassMinSize;
extern const size_t kMaxOpNmaLen;
extern const uint32_t kPassFlag;
extern const uint32_t kMaxDepth;
extern const uint32_t kEltMaxDepth;
extern const int64_t SHAPE_NUMBER_16;
extern const float kRelu6Value;
extern const std::vector<std::string> kSupportFixpipeCubeTypeVec;
extern const std::unordered_set<std::string> kSupportMultipleOutputCubeSet;
extern const std::unordered_set<std::string> kMatMulSet;
extern const std::unordered_set<std::string> kAtomicWriteCubeSet;
extern const std::unordered_set<std::string> kCandidateReluTypes;
extern const std::unordered_set<ge::Format> kMatmulNotSupportFixpipeFormatSet;
extern const std::map<std::string, std::string> kFixpipeInstruction2OpTypeMap;

struct Configtype2Datatype {
  bool has_output_dtype;
  ge::DataType input_dtype;
  ge::DataType output_dtype;
};
using CONFIGDTYPE = Configtype2Datatype;

enum class FixpipeCubeType {
  NotCube = 0,
  Cube = 1,
  CubeMerge = 2
};

enum class FixpipeAbilityType {
  SupportPostEltwiseBroadcast = 0,
  SupportMultipleOutput = 1,
  UseGmAtomicAdd = 2,
  NodeCantAccess = 3,
  FixpipeAbilityTypeBottom
};

using FixpipeAbilityAttr = int64_t;
const FixpipeAbilityAttr kNoFixpipeAbility = 0x00UL;
const FixpipeAbilityAttr kSupportPostEltwiseBroadcast = 0x01UL;
const FixpipeAbilityAttr kSupportMultipleOutput = 0x02UL;
const FixpipeAbilityAttr kUseGmAtomicAdd = 0x04UL;
const FixpipeAbilityAttr kNodeCantAccess = 0x08UL;

extern const std::array<FixpipeAbilityAttr,
    static_cast<size_t>(FixpipeAbilityType::FixpipeAbilityTypeBottom)> kFixpipeAbilityAttrs;

class FixPipeUnit {
 public:
  FixPipeUnit(const std::string &m_unitname, const std::map<std::string, std::vector<CONFIGDTYPE>> &m_optypes)
      : unitname_(m_unitname), opnodes_(m_optypes) {}
  const std::map<std::string, std::vector<CONFIGDTYPE>> &GetNode() const { return opnodes_; }
  const std::string &GetName() const { return unitname_; }
  const std::vector<std::string> &GetDependsUnits() const { return dependunits_; }
  void SetDependUnits(const std::vector<std::string> &depenunits) {
    dependunits_.assign(depenunits.begin(), depenunits.end());
  }
  void SetDependUnitsIndex(const std::vector<uint32_t> &index) { dependunitsindex_.assign(index.begin(), index.end()); }
  const std::vector<uint32_t> &GetDependsUnitsIndex() const { return dependunitsindex_; }
  ~FixPipeUnit();
 private:
  std::string unitname_;
  std::vector<std::string> dependunits_;
  std::vector<uint32_t> dependunitsindex_;
  std::map<std::string, std::vector<CONFIGDTYPE>> opnodes_;
};

class FixPipeNodeInfo {
 public:
  FixPipeNodeInfo() {}
  explicit FixPipeNodeInfo(ge::GNode *node)
      : op_kernel_(node),
        belong_unit_type_(""),
        nodeInfo_fixpipeability_(0),
        isheadnode_(false),
        cube_node_(nullptr),
        belong_unit_index_(0) {}
  FixPipeNodeInfo(ge::GNode *node, ge::GNode *cube_node)
      : op_kernel_(node),
        belong_unit_type_(""),
        nodeInfo_fixpipeability_(0),
        isheadnode_(false),
        cube_node_(cube_node),
        belong_unit_index_(0) {}
  ge::GNode *GetNode() const { return op_kernel_; }
  const std::string &GetBelongUnitType() const { return belong_unit_type_; }
  char GetNodeFixpipeability() const { return nodeInfo_fixpipeability_; }
  bool GetIsHeadNode() const { return isheadnode_; }
  ge::GNode *GetCubeNode() const { return cube_node_; }
  void SetBelongUnitType(const std::string &belong_unit_type) { belong_unit_type_ = belong_unit_type; }
  void SetNodeFixpipeability(char nodeInfo_fixpipeability) { nodeInfo_fixpipeability_ = nodeInfo_fixpipeability; }
  void SetIsHeadNode(bool isheadnode) { isheadnode_ = isheadnode; }
  void SetBelongUnitIndex(uint32_t belong_unit_index) { belong_unit_index_ = belong_unit_index; }
  uint32_t GetBelongUnitIndex() const { return belong_unit_index_; }
  bool operator==(const ge::GNode *input_node) const {
    return (this->GetNode() == input_node);
  }
  ~FixPipeNodeInfo();

 private:
  ge::GNode *op_kernel_;
  std::string belong_unit_type_;
  char nodeInfo_fixpipeability_;
  bool isheadnode_;
  ge::GNode *cube_node_;
  uint32_t belong_unit_index_;
  std::vector<ge::GNode *> node_tofixpipelist_;
};

struct FixpipeMatchParams {
  std::stack<FixPipeNodeInfo> cur_pass;
  std::stack<uint32_t> cur_index;
  uint64_t fixpipe_index;
  explicit FixpipeMatchParams()
      : fixpipe_index(0) {}
};

struct FixPipePassInfoData {
  std::vector<FixPipeNodeInfo> m_opnodes;
  uint32_t pass_index;
  uint32_t m_flag;
  uint32_t unit_index;
};
using FixPipePassInfo = FixPipePassInfoData;

class FixPipeNodePair {
 public:
  FixPipeNodePair(ge::GNode *first, ge::GNode *second) : parent_(first), child_(second) {}
  ge::GNode *GetParent() const { return parent_; }
  ge::GNode *GetChild() const { return child_; }
  ~FixPipeNodePair() {}

 private:
  ge::GNode *parent_;
  ge::GNode *child_;
};

class FixPipeFunctionParam {
 public:
  FixPipeFunctionParam(const std::string &inputname, ge::GNode *fixpipenode, const uint32_t &input_index)
      : inputname_(inputname),
        fixpipenode_(fixpipenode),
        inputindex_(input_index),
        firstnodeindex_(0),
        secondnodeindex_(0),
        datatype_(ge::DT_UNDEFINED),
        srcconstnode_(nullptr) {}
  void SetInputName(const std::string &inputname) { inputname_ = inputname; }
  void SetFixPipeNode(ge::GNode *fixpipenode) { fixpipenode_ = fixpipenode; }
  void SetInputindex(uint32_t input_index) { inputindex_ = input_index; }
  const std::string &GetInputName() const { return inputname_; }
  ge::GNode *GetFixpipeNode() const { return fixpipenode_; }
  uint32_t GetParaIndex() const { return inputindex_; }
  void SetFirstIndex(uint32_t firstnodeindex) { firstnodeindex_ = firstnodeindex; }
  uint32_t GetFirstIndex() const { return firstnodeindex_; }
  void SetSecondIndex(uint32_t secondnodeindex) { secondnodeindex_ = secondnodeindex; }
  uint32_t GetSecondIndex() const { return secondnodeindex_; }
  void SetDataType(const ge::DataType datatype) { datatype_ = datatype; }
  ge::DataType GetDataType() const { return datatype_; }
  void SetSrcConstNode(ge::GNode *srcconstnode) { srcconstnode_ = srcconstnode; }
  ge::GNode *GetSrcConstNode() const { return srcconstnode_; }
  ~FixPipeFunctionParam() {}

 private:
  std::string inputname_;
  ge::GNode *fixpipenode_;
  uint32_t inputindex_;
  uint32_t firstnodeindex_;
  uint32_t secondnodeindex_;
  ge::DataType datatype_;
  ge::GNode *srcconstnode_;
};
using FixPipeFunctionParamPtr = std::shared_ptr<FixPipeFunctionParam>;

class FixpipeComm {
 public:
  FixpipeComm() = default;;
  ~FixpipeComm() = default;;
  static bool ReadPlatFormConfig(const bool &skip_trans, std::vector<std::string> &unit_list,
                                 std::map<std::string, std::vector<std::string>> &depends_list,
                                 std::map<std::string, std::map<std::string, std::vector<CONFIGDTYPE>>> &fixpipe_map);
  static ge::Status CheckPeerOutNode(const ge::GNode *vectornode, const uint32_t &input_index);
  static bool CheckConstValueData(const ge::GNode *vectornode);
  static bool CheckIsInVector(const std::vector<FixPipeNodeInfo> &m_opnodes, const uint32_t &index = 0);
  static FixpipeCubeType GetFixpipeCubeType(const ge::GNode *node_ptr);
  static ge::GNode *GetMergeNodeByCube(const ge::GNode *node_ptr);
  static bool CheckEltwiseCycleExist(const ge::GNode *cur_node,
                                     const std::shared_ptr<ge::fixpipe::FusionCycleDetector> &cycle_detector);
  static void SetFixpipeAbilityAttr(const ge::OpDescPtr &op_desc, const FixpipeAbilityType &fixpipe_ability_type);
  static void UnSetFixpipeAbilityAttr(const ge::OpDescPtr &op_desc, const FixpipeAbilityType &fixpipe_ability_type);
  static bool CheckFixpipeAbilityAttr(const ge::OpDescPtr &op_desc, const FixpipeAbilityType &fixpipe_ability_type);
  static bool RemoveAnchor(const ge::AnchorPtr &outputanchor, const ge::AnchorPtr &inputanchor);
  static bool HasEdge(const ge::AnchorPtr &outputanchor, const ge::AnchorPtr &inputanchor);
  static bool AddEdges(const ge::AnchorPtr &outputanchor, const ge::AnchorPtr &inputanchor, const ge::GNode *output,
                       const ge::GNode *input);
  static std::string GetStrByDataTypeVec(const std::vector<ge::DataType>& data_type_vec);
  static bool GetSupportDN2NZSoc(bool &supportOut2L1Dn2Nz);
  static bool GetConv2DOpType(const ge::GNode *head_node);
  static ge::Status GetConv2DReluSwapForbiddenFlag(const ge::GNode *head_node);
  static ge::Status GetFixpipeUtilFuncSupportFlag(const ge::GNode *head_node);
 private:
  static ge::DataType TransferString(const std::string &configstr);
  static CONFIGDTYPE TransFerConfig2Dtype(const std::string &configstr);
  static ge::GNode *GetConstNode(const ge::GNode *vectornode, uint32_t &depth);
  static ge::GNode *GetConstNode(const ge::GNode *vectornode);
  static bool JudegedataUInt64(uint8_t *data, const size_t &data_size);
  static bool JudgedataFp16(uint8_t *data, const size_t &data_size);
  template <typename T>
  static bool JudgedataImpl(uint8_t *data, const size_t &data_size);
  static bool Judgedata(uint8_t *data, const size_t &data_size, const ge::DataType &data_type);
  static ge::GNode *GetMergeNode(const ge::GNode *node_ptr);
  static bool CheckMergeInput(const ge::GNode *merge_node);
  static bool IsEltwiseNode(const ge::GNode *node);
  static bool CheckCycle(const ge::GNode *cur_node, const std::vector<ge::GNode *> &all_nodes,
                         const std::shared_ptr<ge::fixpipe::FusionCycleDetector> &cycle_detector);
};
}  // namespace fixpipe
}  // namespace ge
#endif  // GE_FIXPIPE_FIXPIPE_COMMON_H_
