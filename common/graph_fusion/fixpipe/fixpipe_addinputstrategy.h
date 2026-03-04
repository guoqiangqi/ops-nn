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
 * \file fixpipe_addinputstrategy.h
 * \brief fixpipe add input strategy
 */

#ifndef GE_FIXPIPE_FIXPIPE_ADDINPUTSTRATEGY_H_
#define GE_FIXPIPE_FIXPIPE_ADDINPUTSTRATEGY_H_

#include <map>
#include <queue>
#include <string>
#include <unordered_set>
#include <vector>

#include "ge/ge_api.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "fixpipe/fixpipe_common.h"
#include "fixpipe/fixpipe_platform_adapter.h"
#include "common/inc/error_util.h"

namespace ge {
namespace fixpipe {
using std::queue;
using std::set;
using std::unordered_set;
class FixPipeAddInputBase {
 public:
  FixPipeAddInputBase(){};
  virtual Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                            const FixPipeFunctionParamPtr &functpara, std::vector<ge::GNode> &new_nodes) const {
    (void)graph;
    (void)match_pass;
    (void)functpara;
    (void)new_nodes;
    return SUCCESS;
  }
  template <typename T>
  Status UpdateSalarInput(ge::GeTensorDescPtr tensor_desc, T value, ge::GeTensorPtr tensornode,
                          const ge::DataType &data_type) const;
  template <typename T>
  Status CreateAndUpdateSalarInput(ge::Graph &graph, const FixPipeFunctionParamPtr &functpara, T value,
                                   const ge::DataType &data_type, std::vector<ge::GNode> &new_nodes) const;
  Status CreateScalarInputNode(ge::Graph &graph, const FixPipeFunctionParamPtr &functpara,
                               const ge::GNode &first_node, const int64_t input_strategy) const;
  void SetClipValue6(ge::Graph &graph, const FixPipeFunctionParamPtr &functpara,
                     ge::DataType dst_datatype, std::vector<ge::GNode> &new_nodes) const;
  Status CloneVectorInput(ge::Graph &graph,
                          const FixPipeNodeInfo &tofuzednode,
                          const FixPipeFunctionParamPtr &functpara,
                          std::vector<ge::GNode> &new_nodes) const;
  Status CreateAndUpdateVectorMulsInput(ge::Graph &graph, const FixPipeFunctionParamPtr &functpara,
                                        const FixPipeNodeInfo &postfuzednode, const FixPipeNodeInfo &tofuzednode,
                                        std::vector<ge::GNode> &new_nodes) const;
  Status CreateNewDataNodeDirect(ge::Graph &graph, ge::GeTensorDescPtr tensor_desc, ge::GeTensorPtr tensornode,
                                 const FixPipeFunctionParamPtr &functpara) const;
  ge::GNode CreateNewDataNodeOnly(ge::Graph &graph, ge::GeTensorDescPtr tensor_desc,
                                  ge::GeTensorPtr tensornode, const std::string &op_name) const;
  ge::GNode GetQuantScaleOffset(const FixPipePassInfo &match_pass,
                                const uint32_t &index,
                                float &scale, float &offset) const;
  Status CreateAndRelinkCastNode(ge::Graph &graph,
                                 const ge::GNode &inputnode,
                                 const ge::GNode &outputnode,
                                 const int &input_index,
                                 std::vector<ge::GNode> &new_nodes) const;
  template <typename T>
  Status CreateAndUpdateVectorMulScalarInput(ge::Graph &graph, const FixPipeFunctionParamPtr &functpara,
                                             const FixPipeNodeInfo &prefuzednode, const T &value,
                                             std::vector<ge::GNode> &new_nodes) const;
  static bool IsScalar(const ge::GeShape &origin_shape);

  static ge::OpDescPtr CreateQuantScaleOpDesc(const std::string &op_name, const ge::OpDescPtr &pre_op_desc,
                                              const ge::OpDescPtr &post_op_desc, const ge::OpDescPtr & input2_op_desc);
  ge::OpDescPtr CreateVectorMulsOpDesc(const std::string &op_name, const ge::OpDescPtr &pre_op_desc,
                                       const ge::OpDescPtr &post_op_desc) const;
  static ge::OpDescPtr CreateVectorMulScalarOpDesc(const std::string &op_name, const ge::OpDescPtr &pre_op_desc,
                                                   const ge::OpDescPtr &post_op_desc, const ge::DataType &data_type);
  Status DoWithClipReluInputWithSingleRelu6(ge::Graph &graph, const FixPipePassInfo &match_pass,
                                            const FixPipeFunctionParamPtr &functpara,
                                            std::vector<ge::GNode> &new_nodes) const;
  static void GetShapeAfterExpandDims(const ge::GeTensorDescPtr &tensor_desc, ge::GeShape &shape);
  static bool CanShapeBroadcast(const ge::GeShape &shape1, const ge::GeShape &shape2);
  static bool CanBroadcast(const ge::GeTensorDescPtr &tensor_desc1,
                           const ge::GeTensorDescPtr &tensor_desc2);
  static ge::GeShape GetBroadcastShape(const ge::GeShape &shape1, const ge::GeShape &shape2);
  static uint32_t IsSameShape(const ge::GeTensorDescPtr &tensor_desc1, const ge::GeTensorDescPtr &tensor_desc2);
  Status UpdateVectorMulsOutputTensorDesc(const ge::GeTensorDescPtr &prenode_inputdesc,
                                          const ge::GeTensorDescPtr &postnode_inputdesc,
                                          ge::GeTensorDesc &out_tensor_desc) const;
  virtual ~FixPipeAddInputBase() {}
};

using FixPipeAddInputPtr = std::shared_ptr<FixPipeAddInputBase>;

class FixPipeAddInputStrategy21 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy22 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy23 : public FixPipeAddInputBase {
public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy24 : public FixPipeAddInputBase {
public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy25 : public FixPipeAddInputBase {
public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
  static void UpdatePostNodeShape(const ge::GNode &pre_node, const ge::GNode &post_node);
  static void UpdateQuantScaleNodeShape(const ge::GNode &quant_scale_node);
};

class AddInputStrategyDequntLut : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy31 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy32 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy33 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy34 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy35 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy36 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy37 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy38 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy41 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy42 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy43 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy44 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy51 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy52 : public FixPipeAddInputBase {
public:
    Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                      const FixPipeFunctionParamPtr &functpara,
                      std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy61 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy62 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy63 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy64 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy71 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy72 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy81 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategy91 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};

class FixPipeAddInputStrategyDefault : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::Graph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::GNode> &new_nodes) const override;
};
}  // namespace fixpipe
}  // namespace ge
#endif  // GE_FIXPIPE_FIXPIPE_ADDINPUTSTRATEGY_H_
