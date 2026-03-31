基于改图接口实现Pass
更新时间：2026/02/25
本节介绍如何通过改图接口封装的自定义Pass，实现对Graph的修改。

Graph的修改功能主要支持两种调用方式：

直接调用接口：用户在构建完Graph后，可直接调用改图接口（详见使用改图接口修改Graph），实时对图结构进行调整。该种方式适用于简单、一次性修改场景。
自定义Pass方式：更推荐的方式是将改图函数封装为自定义Pass，通过REGISTER_CUSTOM_PASS宏完成注册。注册后的Pass可编译为动态库插件，在图优化流程的指定阶段被调用，实现模块化、可复用、可配置的图变换能力。
本章将详细介绍如何开发、注册并集成自定义Pass，助力用户实现高效、灵活的Graph优化策略。

功能介绍
一个改图函数可看作是一个自定义Pass，用户可调用REGISTER_CUSTOM_PASS注册宏，按照指定的Pass名称完成Pass的注册，通过把改图函数编译成动态库插件的方式，注册的Pass在指定阶段被调用，示例代码如下：
#include "register_custom_pass.h"
// 用户自定义改图函数
Status CustomPassFunc(GraphPtr &graph, CustomPassContext &custom_context) {
    // 此处定义图修改具体行为
    return GRAPH_SUCCESS;
}
// 改图Pass注册，注册后的Pass在指定阶段被调用
REGISTER_CUSTOM_PASS("pass_name").CustomPassFn(CustomPassFunc).Stage(CustomPassStage::kBeforeInferShape);
register_custom_pass.h：存储在“CANN软件安装目录/cann/include/register/”目录下，包含该头文件，可使用Pass注册相关类，使用Pass注册相关接口。
Status：成功返回ge::GRAPH_SUCCESS，其他返回值均为失败。建议使用小于0的值作为返回的错误码，大于0的值可能会和框架已使用的错误码产生冲突。
CustomPassFunc：自定义Pass的入口函数，详情请参见回调函数CustomPassFunc。
graph：自定义Pass要修改的图，类型为GraphPtr。
custom_context：CustomPassContext类对象，可参考CustomPassContext提供的方法。
REGISTER_CUSTOM_PASS：注册自定义Pass，"pass_name"可任意命名，详情请参见REGISTER_CUSTOM_PASS。
CustomPassFn：自定义Pass的执行函数，详情请参见CustomPassFn。
Stage：指定Pass执行阶段，详情请参见Stage。
说明
如果用户在改图过程中，需要替换成其他功能的算子，但是该算子CANN不支持，可以通过如下方式自定义该算子：

通过Ascend C自定义该算子，详情请参见《Ascend C算子开发指南》。

将该算子开发完成后，才能正常使用自定义Pass修改graph的功能。

开发示例
此处以MatMul+Add结构融合为GEMM自定义Pass为例，详细介绍如何通过自定义Pass修改Graph，详细可以参见样例源码。

样例仓还提供了“如何通过自定义Pass把Tile+Concat图结构修改为Concat+Tile+Concat图结构”的详细说明，可以从完整样例参考获取链接。

包含的头文件。
#include <iostream>
// 自定义Pass接口头文件
#include "register_custom_pass.h"
// 新增算子头文件
#include "all_ops.h"
// 如果使用Ascend C自定义了算子，需要包含如下头文件：
#include "${INSTALL_DIR}/opp/vendors/<customize>/op_proto/inc/op_proto.h"
其中：${INSTALL_DIR}请替换为CANN软件安装后文件存储路径。以root用户安装为例，则安装后文件存储路径为：/usr/local/Ascend/cann。。<customize>：请修改为Ascend C自定义算子实际工程名。

使用自定义Pass修改Graph。（如下代码仅为示例，不可执行；修改Graph时，只能使用CustomPassContext、Graph~GNode、PassReceiver、PassRegistrationData、REGISTER_CUSTOM_PASS、StreamPassContext中的接口）
namespace {
constexpr const char *kOpNameAdd = "add";
constexpr const char *kOpNameMatMul = "matmul";
constexpr const char *kOpNameGEMM = "gemm";
constexpr const char *kOpNameAlpha = "alpha";
constexpr const char *kOpNameBeta = "beta";
constexpr const char *kAttrNameTransposeA = "transpose_a";
constexpr const char *kAttrNameTransposeB = "transpose_b";
constexpr int32_t kIndex0 = 0;
constexpr int32_t kIndex1 = 1;
constexpr int32_t kIndex2 = 2;
constexpr int32_t kIndex3 = 3;
constexpr int32_t kIndex4 = 4;

// 1.遍历所有节点，寻找MatMul和Add节点
bool FindNodes(GraphPtr &graph, GNode &src_node, GNode &dst_node) {
    auto all_nodes = graph->GetAllNodes();
    bool find_src_node = false;
    bool find_dst_node = false;
    for (auto &node: all_nodes) {
        AscendString node_name;
        auto ret = node.GetName(node_name);
        // 找到MatMul
        if (node_name == kOpNameMatMul) {
            src_node = node;
            find_src_node = true;
            cout << "Find src node: MatMul." << endl;
        // 找到Add
        } else if (node_name == kOpNameAdd) {
            dst_node = node;
            find_dst_node = true;
            cout << "Find dst node: Add." << endl;
        }
    }
    return (find_src_node && find_dst_node);
}
// 2.判断MatMul和Add节点是否有连边关系
bool CheckNodesHaveEdge(GraphPtr &graph, const GNode &src_node, const GNode &dst_node) {
    for (auto &[out_node, _]: src_node.GetOutDataNodesAndPortIndexs(kIndex0)) {
        AscendString node_name;
        auto ret = out_node->GetName(node_name);
        if (node_name == kOpNameAdd) {
            return true; // 直接相连
        }
    }
    return false;
}
// 3.创建和添加GEMM节点
void CreateGEMMNode(GraphPtr &graph, const GNode &src_node, GNode &node_gemm) {
    bool transpose_a = false;
    bool transpose_b = false;
    src_node.GetAttr(kAttrNameTransposeA, transpose_a);
    src_node.GetAttr(kAttrNameTransposeB, transpose_b);
    constexpr float kValue1 = 1;
    TensorDesc alpha_desc(ge::Shape({1}), FORMAT_ND, DT_FLOAT);
    Tensor alpha_tensor(alpha_desc, reinterpret_cast<const uint8_t *>(&kValue1), sizeof(float));
    auto alpha = op::Const(kOpNameAlpha).set_attr_value(alpha_tensor);
    TensorDesc beta_desc(ge::Shape({1}), FORMAT_ND, DT_FLOAT);
    Tensor beta_tensor(beta_desc, reinterpret_cast<const uint8_t *>(&kValue1), sizeof(float));
    auto beta = op::Const(kOpNameBeta).set_attr_value(beta_tensor);

    auto gemm = op::GEMM(kOpNameGEMM);
    gemm.set_attr_transpose_a(transpose_a)
        .set_attr_transpose_b(transpose_b);
    gemm.update_input_desc_alpha(alpha_desc);
    gemm.update_input_desc_beta(beta_desc);

    // 将alpha、beta、gemm节点添加到图中
    auto node_alpha = graph->AddNodeByOp(alpha);
    auto node_beta = graph->AddNodeByOp(beta);
    node_gemm = graph->AddNodeByOp(gemm);

    // 建立alpha、beta与GEMM的数据边
    auto ret = graph->AddDataEdge(node_alpha, kIndex0, node_gemm, kIndex3);
    ret = graph->AddDataEdge(node_beta, kIndex0, node_gemm, kIndex4);
}
// 4.添加新节点的输入输出
bool AddInputsAndOutputs(GraphPtr &graph, const GNode &src_node, const GNode &dst_node, GNode &node_gemm) {
    auto [a, a_output_index] = src_node.GetInDataNodesAndPortIndexs(kIndex0);
    auto [b, b_output_index] = src_node.GetInDataNodesAndPortIndexs(kIndex1);
    int32_t add_node_c_input_index = -1;
    for (size_t i = 0; i < dst_node.GetInputsSize(); ++i) {
        auto [in_node, _] = dst_node.GetInDataNodesAndPortIndexs(i);
        AscendString node_name;
        auto ret = in_node->GetName(node_name);
        if (node_name != kOpNameMatMul) {
            add_node_c_input_index = i;
            break;
        }
    }
    if (add_node_c_input_index == -1) {
        return false;
    }
    auto [c, c_output_index] = dst_node.GetInDataNodesAndPortIndexs(add_node_c_input_index);
    // 建立a、b、c与GEMM的数据边
    auto ret = graph->AddDataEdge(*a, a_output_index, node_gemm, kIndex0);
    if (ret != GRAPH_SUCCESS) {
        return false;
    }
    ret = graph->AddDataEdge(*b, b_output_index, node_gemm, kIndex1);
    ret = graph->AddDataEdge(*c, c_output_index, node_gemm, kIndex2);

    // 更新GEMM的输入/输出描述信息
    TensorDesc input_desc_a;
    ret = src_node.GetInputDesc(kIndex0, input_desc_a);
    ret = node_gemm.UpdateInputDesc(kIndex0, input_desc_a);

    TensorDesc input_desc_b;
    ret = src_node.GetInputDesc(kIndex1, input_desc_b);
    ret = node_gemm.UpdateInputDesc(kIndex1, input_desc_b);

    TensorDesc input_desc_c;
    ret = dst_node.GetInputDesc(add_node_c_input_index, input_desc_c);
    ret = node_gemm.UpdateInputDesc(kIndex2, input_desc_c);

    TensorDesc output_desc_y;
    ret = dst_node.GetOutputDesc(kIndex0, output_desc_y);
    ret = node_gemm.UpdateOutputDesc(kIndex0, output_desc_y);
    return true;
}
// 5.删除旧节点和其连边关系，连接新GEMM节点和输出节点
void RemoveOldNodesEdgesAndAddGemmOutput(GraphPtr &graph, GNode &src_node, GNode &dst_node, GNode &node_gemm) {
    vector<GNode> node_vec{src_node, dst_node};
    // 删除旧节点的所有输入边
    for (auto &node: node_vec) {
        for (size_t i = 0; i < node.GetInputsSize(); ++i) {
            auto [in_node, in_id] = node.GetInDataNodesAndPortIndexs(i);
            if (in_node != nullptr) {
                auto ret = graph->RemoveEdge(*in_node, in_id, node, i);
            }
        }
    }

    // 把旧节点的输出边改为连接到新GEMM
    for (auto &[out_node, out_id]: dst_node.GetOutDataNodesAndPortIndexs(kIndex0)) {
        if (out_node != nullptr) {
            auto ret = graph->RemoveEdge(dst_node, kIndex0, *out_node, out_id);
            ret = graph->AddDataEdge(node_gemm, kIndex0, *out_node, out_id);
        }
    }
    // 最后删除旧节点
    for (auto &node: node_vec) {
        auto ret = graph->RemoveNode(node);
    }
}
} // namespace

// |o>-----------------------------------
// |o>    a  b
// |o>    \ /              a   b    c
// |o>   MatMul  c   ==>   \   |   /
// |o>     \    /            GEMM
// |o>      Add
// |o>-----------------------------------
// 融合说明：本例识别上图中左边的MatMul+Add结构并通过图修改接口替换为右边的单个GEMM节点
// 改图接口返回值说明：本文件中的改图接口需要判断返回值, 基于可读性考虑除了Pass入口函数外，其他函数中的改图接口只接收返回值，但不增加返回值处理代码；如需判断返回值，可配合使用custom_context.SetErrorMessage("xxx")方法
自定义改图Pass注册。
graphStatus FuseMatMulAndAddPass(GraphPtr &graph, CustomPassContext &custom_context) {
    cout << "FuseMatMulAndAddPass begin." << endl;
    GNode src_node;
    GNode dst_node;
    // 1.遍历所有节点，查找MatMul和Add节点
    if (!FindNodes(graph, src_node, dst_node)) {
        cout << "Do not find MatMul or Add node." << endl;
        return GRAPH_SUCCESS;
    }

    // 2.判断MatMul和Add节点是否有连边关系
    if (!CheckNodesHaveEdge(graph, src_node, dst_node)) {
        cout << "There is no edge between src and dst node." << endl;
        return GRAPH_SUCCESS;
    }

    // 3.创建和添加GEMM节点
    GNode node_gemm;
    CreateGEMMNode(graph, src_node, node_gemm);

    // 4.添加新节点的输入输出
    if (!AddInputsAndOutputs(graph, src_node, dst_node, node_gemm)) {
        custom_context.SetErrorMessage("Add inputs and outputs failed.");
        return -1;
    }

    // 5.删除旧节点和其连接边关系，连接新GEMM节点和输出节点
    RemoveOldNodesEdgesAndAddGemmOutput(graph, src_node, dst_node, node_gemm);

    cout << "FuseMatMulAndAddPass end." << endl;
    return GRAPH_SUCCESS;
}
// 使用REGISTER_CUSTOM_PASS注册宏进行改图Pass注册，并指定被调用的阶段
REGISTER_CUSTOM_PASS("FuseMatMulAndAddPass").CustomPassFn(FuseMatMulAndAddPass).Stage(CustomPassStage::kBeforeInferShape);
如何使用自定义Pass
完成上述自定义Pass后，本节简单介绍如何把改图函数编译成动态库插件方式，以便注册的Pass在图编译的最开始被框架调用。详细使用说明请参见样例使用指导。

把开发示例中的改图函数编译成仅以".so"结尾的动态库文件。
把上述".so"动态库文件复制到${INSTALL_DIR}/opp/vendors/xxx/custom_fusion_passes/目录下。（支持设置软链接的方式；".so"文件对执行用户，需要有可读权限）
多个"${INSTALL_DIR}/opp/vendors/xxx"目录按照文本序排序后遍历寻找"custom_fusion_passes/"子目录，单个子目录内的".so"按照文本序加载，非".so"结尾的文件在加载时跳过。

其中，${INSTALL_DIR}请替换为CANN软件安装后文件存储路径。以root用户安装为例，则安装后文件存储路径为：/usr/local/Ascend/cann。
xxx：有且仅有一层自定义目录。
custom_fusion_passes：该目录下不能有子目录。
支持但不限于如下几种入口编译模型文件：
如果要查看上述自定义Pass有没有生效，在编译模型前，需要dump图进行查看：在执行之前设置DUMP_GE_GRAPH环境变量，然后使用如下入口编译模型：
使用ATC工具进行模型转换。ATC工具使用方法请参见《ATC离线模型编译工具用户指南》。
编译Graph为离线模型。
编译并运行Graph。
结果验证
请参见样例使用指导>程序运行>检查执行结果。

设置了dump环境变量后，程序执行完毕，会在当前路径生成ge_onnx*.pbtxt等图文件，用户可以获取如下两张图，随后使用Netron等可视化软件查看：

指定Pass执行阶段在InferShape之前：
ge_onnx_xxxx_PreRunBegin.pbtxt：融合前的图
ge_onnx_xxxx_RunCustomPassBeforeInfershape.pbtxt：融合后的图
以MatMul+Add融合为GEMM自定义Pass为例，查看融合前的图结构为：



通过自定义Pass修改后的图结构如下所示，可以看出MatMul+Add结构已经替换为单个GEMM节点。



指定Pass执行阶段在InferShape之后：
ge_onnx_xxxx_PrepareAfterInferFormatAndShape.pbtxt：融合前的图
ge_onnx_xxxx_RunCustomPass_AfterInferShape.pbtxt：融合后的图
以BatchMatMulV2融合为Transpose+Mul+ReduceSum自定义Pass为例，查看融合前的图结构为：



通过自定义Pass修改后的图结构如下所示，可以看出BatchMatMulV2已经替换为Transpose+Mul+ReduceSum三个节点。



指定Pass执行阶段在内置的原图融合Pass之后执行：
ge_onnx_xxxx_OptimizeOriginalGraph_FeGraphFusionAfter.pbtxt：融合前的图
ge_onnx_xxxx_RunCustomPassAfterBuiltinFusionPass.pbtxt：融合后的图
以在子图的Data-Sqrt结构中间插入Abs算子为例，查看融合前的图结构为：

通过自定义Pass修改后的图结构如下所示，可以看出Abs算子已经插入Data-Sqrt结构。

基于Pattern匹配实现Pass
更新时间：2026/02/25
为提高自定义融合 Pass 的开发效率，本章提供了一组基于图结构的匹配与替换接口，用于实现Pass的构建。整个融合行为的逻辑可分为以下三个步骤：

1. 匹配：通过Pattern来定义一种图结构，进行子图结构的匹配查找。

2. 决策：根据匹配结果，结合更具体的条件，判断该匹配是否满足融合要求。

3. 替换：在确认可融合后，执行图结构的替换操作，完成优化。

图1 逻辑架构图

逻辑架构如所示图1，相关核心概念解释如下：

Pattern（模式）：在图匹配过程中，Pattern用于描述子图结构特征的模板或规则，通过图匹配算法在Graph中查找符合特定规则的子图。
PatternMatcher（匹配器）：执行匹配算法的核心对象，它接收一个Pattern，并按照Pattern中定义的子图结构去Graph中查找符合定义的子图。
GraphRewriter（重写器）：执行改图的核心对象，接收匹配到的子图边界及目标Replacement图（替换后），将原子图节点替换为Replacement中的节点结构，完成图的重构。
开发者通过继承GE提供的基类并重写其方法来实现自定义融合Pass， 接着调用注册宏将Pass注册到指定阶段，根据应用场景的不同，GE提供两类基类供继承：

通用子图融合（1:1或复杂拓扑替换）场景：适用于需匹配完整子图结构并整体替换为另一子图的场景
继承PatternFusionPass类实现自定义融合Pass类，并通过REG_FUSION_PASS注册宏将Pass注册到指定阶段。

单节点替换（单节点替换为N个节点）场景，继承DecomposePass类实现自定义融合Pass类，并通过REG_DECOMPOSE_PASS注册宏将Pass注册到指定阶段。
场景介绍
通用子图融合（1:1或复杂拓扑替换）场景融合Pass开发
本节首先对该场景下涉及的核心数据结构PatternFusionPass进行介绍，其次介绍开发过程中需要重写的3个函数：Patterns、MeetRequirements与Replacement，最后介绍如何将Pass注册到指定阶段。

PatternFusionPass类声明如下：

class PatternFusionPass : public FusionBasePass {
 public:
  Status Run(GraphPtr &graph, CustomPassContext &pass_context) override;
 protected:
  virtual std::vector<PatternUniqPtr> Patterns() = 0;
  virtual bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result);
  virtual GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) = 0;
};
Run函数调用Patterns获取模板的拓扑Pattern，将Pattern在目标Graph中逐一匹配，调用MeetRequirements对匹配到的Pattern作出是否需要被替换的判断，最后通过Replacement获取目标结构，将满足替换条件的Pattern进行替换。

开发者通过继承PatternFusionPass类并重写Patterns、MeetRequirements与Replacement函数实现自定义融合Pass的开发。函数介绍如下：

展开
函数

说明

是否必须重写

Patterns

定义在目标图中匹配的模板拓扑；返回一个或多个图结构指针。

是

MeetRequirements

对Patterns匹配到的图结构按条件进行过滤；输入匹配结果，返回布尔值。

否，默认直接返回true

Replacement

定义替换结构；输入匹配结果，返回图指针。

是

Patterns
Patterns用于定义目标图中匹配的一个或多个模板拓扑，使用EsGraphBuilder构建一张DAG（Directed Acyclic Graph，有向无环图）图来表达Pattern，如下所示：

std::vector<PatternUniqPtr> Patterns() override {
  std::vector<PatternUniqPtr> patterns;
  // 使用EsGraphBuilder构建pattern
  auto graph_builder = es::EsGraphBuilder("pattern");
  // 此处定义pattern
  // ...
  // 初始化Pattern对象
  auto graph = graph_builder.BuildAndReset({xxx});
  auto pattern = std::make_unique<Pattern>(std::move(*graph));
  patterns.emplace_back(std::move(pattern));
  // 可以继续向patterns中添加多个pattern
  // ...
  return patterns;
}
其中，EsGraphBuilder为图构建器类，用于构建计算图。 推荐开发者使用ES接口进行Pattern的定义，其提供了定义输入、常量与算子等接口，以下是使用ES API定义一个ReLu单算子pattern的示例：

std::vector<PatternUniqPtr> patterns;
// 创建一个EsGraphBuilder实例，用于构建计算图，图的名称为pattern
auto graph_builder = es::EsGraphBuilder("pattern");
auto data = graph_builder.CreateInput(0);
auto relu = es::Relu(data);
// 构建并重置图，将{relu}作为输出节点
auto graph = graph_builder.BuildAndReset({relu});
// 将graph移动到Pattern构造函数中创建pattern对象
auto pattern = std::make_unique<Pattern>(std::move(*graph));
patterns.emplace_back(std::move(pattern));
说明
用于匹配的Pattern需要满足自包含（除了边界的输出算子，边界内所有算子的数据输出消费者都要在边界内），非自包含的Pattern不会被匹配。

除了上文中提到的使用EsGraphBuilder构建Pattern，GE还提供了两种接口实现对Pattern更细粒度的定义：

CaptureTensor
定义过程中可以捕获Pattern中的一个Tensor，从而在MatchResult中可以按序获取。方法声明如下，入参node_output为NodeIo类型，由节点与索引组成，表示为某个节点的某个输出。

// CaptureTensor声明
Pattern &CaptureTensor(const NodeIo &node_output);

// NodeIo结构体
struct NodeIo {
  GNode node;
  int64_t index;
};
调用CaptureTensor捕获data示例如下：

std::vector<PatternUniqPtr> patterns;
// 创建一个EsGraphBuilder实例，用于构建计算图，图的名称为pattern
auto graph_builder = es::EsGraphBuilder("pattern");
auto data = graph_builder.CreateInput(0);
auto relu = es::Relu(data);
// 构建计算图，构建的图仅包含data -> ReLU(relu)的结构
auto graph = graph_builder.BuildAndReset({relu});
// 创建一个Pattern实例，用构建好的图初始化
auto pattern = std::make_unique<Pattern>(std::move(*graph));
// 调用CaptureTensor捕获data
pattern->CaptureTensor({*relu.GetProducer(), 0})
patterns.emplace_back(std::move(pattern));
PatternMatcherConfig
构造自定义Pass可以传入PatternMatcherConfig，以使能Const值匹配能力与IR属性及其值匹配能力。基类PatternFusionPass构造函数如下：

explicit PatternFusionPass(std::unique_ptr<PatternMatcherConfig> match_config);
使用PatternMatcherConfigBuilder来构造PatternMatcherConfig，类PatternMatcherConfigBuilder提供两个函数作为匹配能力的开关：

EnableConstValueMatch：开启Const值匹配，在匹配过程中将对Pattern中定义的Const/Constant进行值的匹配，值相等才认为匹配成功。
EnableIrAttrMatch：开启IR属性及其值匹配，Pass将在Pattern匹配过程中对Pattern中节点上携带的IR属性的数量和值进行匹配。
以下为名为CustomFusionPass的自定义Pass类打开Const值匹配的构造函数示例：

explicit CustomFusionPass() : PatternFusionPass(PatternMatcherConfigBuilder().EnableConstValueMatch().Build()) {}
MeetRequirements
对于Patterns获取到的匹配结果，在MeetRequirements中进行筛选。从上文Run函数的实现中可以看到，每个MatchResult类型的匹配结果作为MeetRequirements的入参，通过MatchResult开发者可以获取匹配结果的信息进行筛选，最后返回的布尔值作为是否替换该匹配结果的依据，如下所示：

bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
  // 可以使用传入的match_result对匹配结果进行筛选
  // 满足条件返回true
  if (IsSatisfy(match_result)) {
    return true;
  }
  // 不满足条件返回false
  return false;
}
MatchResult是匹配结果类，包含匹配结果的节点、连边等信息。开发者可以使用MatchResult成员函数获取匹配结果的相关信息以进行筛选，以下是使用GetCapturedTensor成员函数校验ReLu输出是否为动态shape的示例：

NodeIo relu_output;
// 尝试从match_result中获取第一个捕获的输出张量，存储到relu_output
if(match_result->GetCapturedTensor(0,relu_output) != GRAPH_SUCCESS){
  return false;
}
TensorDesc relu_out_tensor_desc;
// 从relu_output中获取输出张量描述信息
relu_output.node.GetOutputDesc(relu_output.index, relu_out_tensor_desc);
if (relu_out_tensor_desc.GetShape().GetShapeSize() != -1){
  return false;
}
return true;
Replacement
Replacement中定义目标结构，替换与Patterns中匹配且MeetRequirements为true的部分。与Patterns一样，使用EsGraphBuilder定义结构，此处不再赘述：

GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
  auto replacement_graph_builder = es::EsGraphBuilder("replacement");
  // 此处定义替换结构
  // ...
  return replacement_graph_builder.BuildAndReset({r_a});
}
说明
如果Pass注册阶段在InferShape后，需要在Replacement中自行调用GeUtils::InferShape， 此外如果要使用GeUtils::CheckNodeSupportOnAicore判断目标结构是否支持，该函数的调用需要在InferShape之后。

注册自定义融合Pass：

完成对融合pass的定义后，需要使用注册宏REG_FUSION_PASS将其注册到对应阶段，如下是将名为CustomFusionPass的自定义Pass注册到kBeforeInferShape阶段的示例：

REG_FUSION_PASS(CustomFusionPass).Stage(CustomPassStage::kBeforeInferShape);
各阶段详细说明请参见Stage。

单节点替换（单节点替换为N个节点）场景融合Pass开发
该场景下的Pass继承的基类为DecomposePass。由于被替换结构是单个节点，此处Pattern不再需要通过Patterns定义，而是在构造函数中直接传入算子类型，如下所示：

class CustomOne2NPass : public DecomposePass {
 public:
  CustomOne2NPass(const std::vector<AscendString> &op_types) : DecomposePass(op_types) {}
与通用子图融合场景类似，继承自DecomposePass的Pass也需要重写MeetRequirements与Replacement，但两方法的入参类型不再是MatchResult而是GNode，即通过构造时传入的op_types在图中匹配到的节点。

bool MeetRequirements(const GNode &matched_node) override {
    ...
}
GraphUniqPtr Replacement(const GNode &matched_node) override {
    ...
} 	
注册自定义融合Pass：

如下是使用注册宏REG_DECOMPOSE_PASS将Conv2D作为op_types初始化CustomOne2NPass，并将其注册在kAfterInferShape的示例：

REG_DECOMPOSE_PASS(CustomOne2NPass, {"Conv2D"}).Stage(CustomPassStage::kAfterInferShape);
开发示例
此处以MatMul+Add结构融合为GEMM自定义Pass为例（对应上述一般场景下的融合Pass开发），详细介绍如何通过自定义融合Pass修改Graph，详细可以参见样例源码。样例仓还提供了更多样例，用户可以单击融合Pass样例进行查看。

修改前后的图结构如下，本例识别图中左边的MatMul+Add结构并通过图修改接口替换为右边的单个GEMM节点：

// |o>-----------------------------------
// |o>      a  b
// |o>      \ /                a    b    c
// |o>     MatMul     c   ==>   \   |   /
// |o>        \      /            GEMM
// |o>           Add
// |o>-----------------------------------
包含的头文件。
#include <iostream>
// 自定义融合Pass接口头文件
#include "ge/fusion/pass/pattern_fusion_pass.h"
// ES接口头文件
#include "es_all_ops.h"
使用自定义Pass修改Graph。
class FuseMatMulAndAddPass : public PatternFusionPass {
 protected:
  // 重写Patterns
  std::vector<PatternUniqPtr> Patterns() override {
    std::cout << "Define pattern for FuseMatMulAndAddPass" << std::endl;
    std::vector<PatternUniqPtr> patterns;
    // 创建一个EsGraphBuilder实例，用于构建计算图，图的名称为pattern0
    auto graph_builder0 = es::EsGraphBuilder("pattern0");
    auto [a0, b0, c0] = graph_builder0.CreateInputs<3>();
    auto matmul0 = es::MatMul(a0, b0);
    auto add0 = es::Add(matmul0, c0);
    // 构建并重置图
    auto graph0 = graph_builder0.BuildAndReset({add0});
    auto pattern0 = std::make_unique<Pattern>(std::move(*graph0));
    patterns.emplace_back(std::move(pattern0));

    return patterns;
  }
  // 重写Replacement
  GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
    std::cout << "Define replacement for FuseMatMulAndAddPass" << std::endl;
    // 构建替换后的图
    auto replace_graph_builder = es::EsGraphBuilder("replacement");
    auto [r_a, r_b, r_c] = replace_graph_builder.CreateInputs<3>();
    auto alpha_const = replace_graph_builder.CreateScalar(1);
    auto beta_const = replace_graph_builder.CreateScalar(1);
    auto gemm = es::GEMM(r_a, r_b, r_c, alpha_const, beta_const);
    // 构建并重置图
    return replace_graph_builder.BuildAndReset({gemm});
  }
};
注册自定义融合Pass。
// 使用REG_FUSION_PASS注册宏进行改图Pass注册，并指定被调用的阶段
REG_FUSION_PASS(FuseMatMulAndAddPass).Stage(CustomPassStage::kBeforeInferShape);
如何使用自定义Pass
完成上述自定义Pass后，本节简单介绍如何把改图函数编译成动态库插件方式，以便注册的Pass在图编译阶段被框架调用。详细使用说明请参见样例使用指导。

把开发示例中的改图函数编译成仅以".so"结尾的动态库文件。
编译成功后，执行make install命令，将上述".so"动态库文件安装到${INSTALL_DIR}/opp/vendors/xxx/custom_fusion_passes/目录下。（支持设置软链接的方式；".so"文件对执行用户，需要有可读权限）
多个"${INSTALL_DIR}/opp/vendors/xxx"目录按照文本序排序后遍历寻找"custom_fusion_passes/"子目录，单个子目录内的".so"按照文本序加载，非".so"结尾的文件在加载时跳过。

其中，${INSTALL_DIR}请替换为CANN软件安装后文件存储路径。以root用户安装为例，则安装后文件存储路径为：/usr/local/Ascend/cann。
xxx：有且仅有一层自定义目录。
custom_fusion_passes：该目录下不能有子目录。
支持但不限于如下几种入口编译模型文件：
如果要查看上述自定义Pass有没有生效，在编译模型前，需要dump图进行查看：在执行之前设置DUMP_GE_GRAPH环境变量，然后使用如下入口编译模型：
使用ATC工具进行模型转换。ATC工具使用方法请参见《ATC离线模型编译工具用户指南》。
编译Graph为离线模型。
编译并运行Graph。
结果验证
请参见样例使用指导>程序运行>查看运行结果。

设置了dump环境变量后，程序执行完毕，会在当前路径生成ge_onnx*.pbtxt等图文件，用户可以获取如下两张图（以指定Pass执行阶段在InferShape之前为例），然后使用Netron等可视化软件查看：
ge_onnx_xxxx_PreRunBegin.pbtxt：融合前的图
ge_onnx_xxxx_RunCustomPassBeforeInfershape.pbtxt：融合后的图
查看融合前的图结构为：



通过自定义Pass修改后的图结构如下所示，可以看出MatMul+Add结构已经替换为单个GEMM节点。




什么是ES
更新时间：2026/02/25
本章节介绍一种极简构图的方式，旨在提升构图的易用性。

ES（Eager Style）是一套函数风格的构图API，其语法类似Torch Eager模式脚本，因此称为Eager Style； 特点是通过函数表达连边和传递IR（Intermediate Representation）信息，相比通过算子原型（即IR）构建Graph的方式，ES构图的方式可以使用更少的代码量来构图，提升构图易用性的同时兼顾了一定的防呆能力。整体逻辑视图如下：



ES整体分为三个关键组件：

ES基础数据结构：提供EsGraphBuilder、EsTensorHolder等ES构图基础数据结构API，详情请参见ES接口。
ES Code Generator：读取算子原型，生成每个算子的构图API的可执行程序。
Generated ES 构图API：由ES Code Generator在构建时生成或者已包含在CANN软件包中，用户可直接使用的构图API。
ES系列构图API有如下特点：

基于算子原型自动CodeGen得来。
支持多语言：支持C、C++、Python三种语言。
从API、ABI、IR语义三个维度支持向前、向后兼容。
ES构图API与IR的映射关系
在三种语言中，ES构图API与IR的映射逻辑相同，每个IR映射为一个函数，函数名取自IR类型（C接口前面会有Es前缀）。函数参数依次对应算子的输入和属性，返回值对应输出。

例如，算子Foo IR原型定义如下：

REG_OP(Foo)
    .INPUT(x1)
    .INPUT(x2)
    .OUTPUT(y1)
    .ATTR(a1, Int, 10)
    .ATTR(a2, Int, 20)
    .OP_END_FACTORY_REG(Foo)
在上述IR原型定义中，算子类型为Foo，算子输入为x1和x2，输出为y1，属性为a1和a2（默认值分别为10和20）；在ES构图API中，其对应的函数原型为：

函数名：Foo（C++ / Python）或EsFoo（C）。
参数：共 4 个，依次为x1、x2、a1、a2。
返回值：输出y1。
根据上述原则，生成的ES构图API函数原型实例为：

C语言
EsCTensorHolder* EsFoo(EsCTensorHolder* x1, EsCTensorHolder* x2, int64_t a1,  int64_t a2);
C++语言
namespace ge {
namespace es {
EsTensorHolder Foo(const EsTensorLike &x1, const EsTensorLike &x2, int64_t a1 = 10,  int64_t a2 = 20);
}
}
在C++语言中：

使用TensorLike类型表达输入，以支持实参可以直接传递数值的情况，比如Foo(t0, float(1.0))。
为表达IR原型中某些属性是可选的，在ES构图API函数原型中可以通过为其设置默认参数来标识。
Python语言
def Foo(x1: Union[TensorHolder, TensorLike] , x2: Union[TensorHolder, TensorLike], *, a1: int = 10, a2 : int = 20) -> TensorHolder:
在Python语言中，使用位置参数表示输入，关键字参数表示属性。该方式既能清晰区分输入与属性，又便于扩展与兼容。

头文件/模块拆分策略
每个IR原型定义在ES中对应一个独立的头文件（C和C++）及一个对应的Python模块（.py文件），例如上述Foo IR原型定义对应生成的ES头文件为：

C语言：es_Foo_c.h
C++语言：es_Foo.h
Python语言：es_Foo.py
同时为提升多语言使用体验，ES提供聚合接口，单个头文件和聚合文件的命名规则请参考生成产物说明。

通过ES构建Graph
更新时间：2026/02/25
功能介绍
使用ES构建Graph，整体流程分为如下四个步骤：



其中：

创建图构建器：初始化图构建器实例，用于提供构图所需的上下文、工作空间及构建相关方法。
添加起始节点：起始节点指无输入依赖的节点，通常包括图的输入（如Data节点）和权重常量（如Const节点）。
添加中间节点：中间节点为具有输入依赖的计算节点，通常由用户构图逻辑生成，并通过已有节点作为输入连接。
设置图输出：明确图的输出节点，作为计算结果的终点。
构图过程中，主要涉及两个对象， 以C++为例：

Graph：表示最终构建完成的计算图，是构图的目标产物。
EsGraphBuilder：构图辅助类，提供节点添加、连接、属性设置等方法，并记录构图过程的中间状态。EsGraphBuilder仅在构图阶段存在，用于承载中间构建信息，是APP构图时直接操作的对象。在构图完成后，其内部状态被封装为Graph实例返回，EsGraphBuilder本身及其相关资源被释放。
构建Graph实例
以下是使用C、C++、Python三种语言实现ES构图的实例，以构造一个“两个输入求和”计算图为例：

C代码示例：
#include "es_math_ops_c.h"                        // Add算子所在的聚合头文件，里面包含了所有算子的头文件合集以及图构建器等基础结构的头文件
// 1. 创建图构建器（EsCGraphBuilder）
EsCGraphBuilder *builder = EsCreateGraphBuilder("graph_name");
// 2. 添加起始节点
EsCTensorHolder *data0 = EsCreateGraphInput(builder, 0); // 添加第1个输入节点
EsCTensorHolder *data1 = EsCreateInput(builder, 1); // 添加第2个输入节点
// 3. 添加中间节点
EsCTensorHolder *add = EsAdd(data0, data1);        // 添加加法计算节点（不再需要显式传入builder）
// 4. 设置图输出
EsSetOutput(add, 0);                                // 将add节点设置为图的第1个输出
// 5. 完成构图，返回最终图对象
EsGraph *graph = EsBuildGraphAndReset(builder); // 获取构建完成的图
// 6.释放builder及其管理的过程资源
EsDestroyGraphBuilder(builder);
相关接口说明请参见ES接口。

CPP代码示例：
#include "es_math_ops.h"                            // Add算子所在的聚合头文件，里面包含了所有算子的头文件合集以及图构建器等基础结构的头文件
namespace ge {
namespace es {
// 1. 创建图构建器（EsGraphBuilder）
EsGraphBuilder builder("graph_name");
// 2. 添加2个输入节点
EsTensorHolder [data0, data1] = builder.CreateInputs<2>();
// 3. 添加中间节点，C++中，加减乘除等常用运算符被重载，可以直接使用
EsTensorHolder add = data0 + data1;
// 4. 设置图输出
builder.SetOutput(add, 0);
// 5. 完成构图，获取构造好的Graph对象，builder中的资源随析构而销毁
std::unique_ptr<ge::Graph> graph = builder.BuildAndReset();
}
}
相关接口说明请参见ES接口。

Python代码示例：
使用Python代码构图之前，需要先安装生成ES构图API（可选）中生成的whl包，安装示例如下：

pip3 install {OUTPUT_PATH}/whl/es_math-1.0.0-py3-none-any.whl
构图示例代码如下：
from ge.es import GraphBuilder
from ge.es.math import Add
# 1. 创建图构建器（EsBuilder）
builder = GraphBuilder("graph_name")
# 2. 添加 2 个输入节点
data0, data1 = builder.create_inputs(2)
# 3. 添加中间节点 Python中，加减乘除等常用运算符被重载，可以直接使用
add = data0 + data1
# 4. 设置图输出
builder.set_output(add, 0)
# 5. 完成构图，返回最终图对象
graph = builder.build_and_reset()
源码仓还给出了如下各种场景的ES构图样例，供用户参考：

表1 ES构图sample
展开
特性

获取链接

备注

控制边场景的ES构图

C++代码示例

Python代码示例

参见README执行相关操作。

控制算子场景的ES构图

C++代码示例

Python代码示例

动态输入场景的ES构图

C++代码示例

Python代码示例

动态输出场景的ES构图

C++代码示例

Python代码示例

设置普通属性的ES构图

C++代码示例

Python代码示例

普通输入的ES构图

C++代码示例

Python代码示例

操作符重载的ES构图

C++代码示例

Python代码示例

可选输入场景的ES构图

C++代码示例

Python代码示例

私有属性场景的ES构图

C++代码示例

Python代码示例

transformer场景（部分片段）的ES构图

C++代码示例

Python代码示例

自定义ES API并构图

单击custom_es_api获取样例，参见README执行相关操作。


N:\dev-code2\canndev\ops\built-in\fusion_pass\graph_fusion\ai_core\matmul\weight_quant_batch_matmul\weight_quant_batch_matmul_v2_transpose_fusion_pass.cc
N:\dev-code2\canndev\ops\built-in\fusion_pass\graph_fusion\ai_core\matmul\weight_quant_batch_matmul\weight_quant_batch_matmul_v2_transpose_fusion_pass.h
以下融合规则是由上述文件中的内容，重构而成
matmul/weight_quant_batch_matmul_v2/op_graph/fusion_pass/weight_quant_batch_matmul_v2_transpose_fusion_pass.cpp
/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2023. All rights reserved.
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
 * \file weight_quant_batch_matmul_v2_transpose_fusion_pass.cc
 * \brief weight_quant_batch_matmul_v2_transpose fusion pass (pattern-based)
 */

#include "weight_quant_batch_matmul_v2_transpose_fusion_pass.h"

#include <cmath>
#include <string>
#include <vector>

#include "common/inc/error_util.h"
#include "ge/ge_utils.h"
#include "graph/utils/type_utils.h"
#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "es_math_ops.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {
static const char *kFusedOpType = "WeightQuantBatchMatmulV2TransposeFusionPass";
static const char *kFusedOpTypeNZ = "WeightQuantBatchMatmulV2TransposeNZFusionPass";
static const char *kOpTypeTranspose = "Transpose";
static const char *kOpTypeTransposeD = "TransposeD";
static const char *kOpTypeReshape = "Reshape";
static const char *kOpTypeWeightQuantBatchMatmulV2 = "WeightQuantBatchMatmulV2";

static const int kXIndex = 0;
static const int kWeightIndex = 1;
static const int kAntiquantScaleIndex = 2;
static const int kAntiquantOffsetIndex = 3;
static const int64_t kWeightQuantBatchMatmulV2CaptureIdx = 0;

static const int64_t MIN_NODE_NUM = 3;

bool IsTargetPlatform() {
  PlatformInfo platform_info;
  OptionalInfo optional_info;
  if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS) {
    OP_LOGW(kFusedOpType, "Get platform info failed");
    return false;
  }

  bool support_l0c2out = platform_info.ai_core_intrinsic_dtype_map.find("Intrinsic_fix_pipe_l0c2out") !=
                        platform_info.ai_core_intrinsic_dtype_map.end();
  if (!support_l0c2out) {
    OP_LOGD(kFusedOpType, "Platform does not support l0c2out");
    return false;
  }

  return true;
}

bool CheckNodeDtype(const NodeIo& x_node_io, const NodeIo& weight_node_io, const NodeIo& output_node_io) {
  TensorDesc x_desc;
  x_node_io.node.GetInputDesc(x_node_io.index, x_desc);
  DataType x_dtype = x_desc.GetDataType();

  TensorDesc weight_desc;
  weight_node_io.node.GetInputDesc(weight_node_io.index, weight_desc);
  DataType weight_dtype = weight_desc.GetDataType();

  TensorDesc output_desc;
  output_node_io.node.GetOutputDesc(output_node_io.index, output_desc);
  DataType output_dtype = output_desc.GetDataType();

  // Check x dtype: must be FLOAT16 or BF16
  if (x_dtype != DT_FLOAT16 && x_dtype != DT_BF16) {
    OP_LOGD(kFusedOpType, "Input x dtype is %s, must be FLOAT16 or BF16",
             TypeUtils::DataTypeToSerialString(x_dtype).c_str());
    return false;
  }

  // Check weight dtype: must be INT4, INT8, INT32, FLOAT, FLOAT4_E2M1, FLOAT8_E4M3FN, or HIFLOAT8
  if (weight_dtype != DT_INT4 && weight_dtype != DT_INT8 && weight_dtype != DT_INT32 &&
      weight_dtype != DT_FLOAT && weight_dtype != DT_FLOAT4_E2M1 &&
      weight_dtype != DT_FLOAT8_E4M3FN && weight_dtype != DT_HIFLOAT8) {
    OP_LOGD(kFusedOpType, "Input weight dtype is %s, must be INT4/INT8/INT32/FP32/FP4_E2M1/FP8_E4M3FN/HIFLOAT8",
             TypeUtils::DataTypeToSerialString(weight_dtype).c_str());
    return false;
  }

  // Check output dtype: must be FLOAT16, BF16, or INT8
  if (output_dtype != DT_FLOAT16 && output_dtype != DT_BF16 && output_dtype != DT_INT8) {
    OP_LOGD(kFusedOpType, "Output dtype is %s, must be FLOAT16/BF16/INT8",
             TypeUtils::DataTypeToSerialString(output_dtype).c_str());
    return false;
  }

  return true;
}

bool CheckNodeShape(const NodeIo& x_node_io, const NodeIo& weight_node_io) {
  TensorDesc x_desc;
  if (x_node_io.node.GetInputDesc(x_node_io.index, x_desc) != SUCCESS) {
    if (x_node_io.node.GetOutputDesc(x_node_io.index, x_desc) != SUCCESS) {
      OP_LOGD(kFusedOpType, "Failed to get x shape");
      return false;
    }
  }
  Shape x_shape = x_desc.GetShape();

  TensorDesc weight_desc;
  if (weight_node_io.node.GetInputDesc(weight_node_io.index, weight_desc) != SUCCESS) {
    if (weight_node_io.node.GetOutputDesc(weight_node_io.index, weight_desc) != SUCCESS) {
      OP_LOGD(kFusedOpType, "Failed to get weight shape");
      return false;
    }
  }
  Shape weight_shape = weight_desc.GetShape();

  // Check shape length: must be 2
  if (x_shape.GetDimNum() != 2 || weight_shape.GetDimNum() != 2) {
    OP_LOGD(kFusedOpType, "Input x and weight shape must be 2D, got %zu and %zu",
             x_shape.GetDimNum(), weight_shape.GetDimNum());
    return false;
  }

  return true;
}

static Status InferShape(const GraphUniqPtr& replace_graph, const std::vector<SubgraphInput>& subgraph_inputs)
{
    OP_LOGD(kFusedOpType, "Begin infershape for replacements.");
    std::vector<Shape> input_shapes;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
    }
    return GeUtils::InferShape(*replace_graph, input_shapes);
}

bool HasTransposeNode(const std::vector<SubgraphInput>& subgraph_inputs, int input_index) {
  auto input_nodes = subgraph_inputs[input_index].GetAllInputs();
  if (!input_nodes.empty()) {
    AscendString node_type;
    input_nodes[0].node.GetType(node_type);
    if (node_type == kOpTypeTranspose || node_type == kOpTypeTransposeD) {
      return true;
    }
  }
  return false;
}

bool SetTransposeAttribute(GNode& node, const char* attr_name, bool attr_value, bool has_transpose_node) {
  bool final_value = has_transpose_node ? !attr_value : attr_value;
  if (node.SetAttr(attr_name, final_value) != SUCCESS) {
    OP_LOGE(kFusedOpType, "Failed to set %s attribute", attr_name);
    return false;
  }
  return true;
}

bool ProcessTransposeAttributes(
    const std::unique_ptr<MatchResult>& match_result,
    const std::vector<SubgraphInput>& subgraph_inputs,
    GNode& weight_quant_node) {
  
  NodeIo captured_weight_quant_node;
  if (match_result->GetCapturedTensor(kWeightQuantBatchMatmulV2CaptureIdx, captured_weight_quant_node) != SUCCESS) {
    OP_LOGE(kFusedOpType, "Failed to get WeightQuantBatchMatmulV2 node from match_result");
    return false;
  }

  bool transpose_x = false;
  bool transpose_weight = false;
  if (captured_weight_quant_node.node.GetAttr("transpose_x", transpose_x) != SUCCESS) {
    OP_LOGE(kFusedOpType, "Failed to get transpose_x attribute from captured node");
    return false;
  }
  if (captured_weight_quant_node.node.GetAttr("transpose_weight", transpose_weight) != SUCCESS) {
    OP_LOGE(kFusedOpType, "Failed to get get transpose_weight attribute from captured node");
    return false;
  }

  bool has_transpose_x = HasTransposeNode(subgraph_inputs, kXIndex);
  bool has_transpose_weight = HasTransposeNode(subgraph_inputs, kWeightIndex);

  if (!SetTransposeAttribute(weight_quant_node, "transpose_x", transpose_x, has_transpose_x)) {
    return false;
  }
  if (!SetTransposeAttribute(weight_quant_node, "transpose_weight", transpose_weight, has_transpose_weight)) {
    return false;
  }

  return true;
}

// Helper functions for pattern creation
static PatternUniqPtr MakePatternTransposeX() {
  auto graph_builder = es::EsGraphBuilder("WeightQuantBatchMatmulV2TransposeX");
  auto [input_x, input_weight, input_scale, input_offset] = graph_builder.CreateInputs<4>();
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_x = es::Transpose(input_x, perm_tensor);
  auto weight_quant = es::WeightQuantBatchMatmulV2(transpose_x, input_weight, input_scale, input_offset);

  auto graph = graph_builder.BuildAndReset({weight_quant});
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  pattern->CaptureTensor({*weight_quant.GetProducer(), 0});
  return std::move(pattern);
}

static PatternUniqPtr MakePatternTransposeWeight() {
  auto graph_builder = es::EsGraphBuilder("WeightQuantBatchMatmulV2TransposeWeight");
  auto [input_x, input_weight, input_scale, input_offset] = graph_builder.CreateInputs<4>();
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_weight = es::Transpose(input_weight, perm_tensor);
  auto weight_quant = es::WeightQuantBatchMatmulV2(input_x, transpose_weight, input_scale, input_offset);

  auto graph = graph_builder.BuildAndReset({weight_quant});
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  pattern->CaptureTensor({*weight_quant.GetProducer(), 0});

  return std::move(pattern);
}

static PatternUniqPtr MakePatternTransposeXWeightScaleOffset(bool hasAntiQuantOffset) {
  auto graph_builder = es::EsGraphBuilder("WeightQuantQUantBatchMatmulV2TransposeScaleOffset");
  auto [input_x, input_weight, input_scale, input_offset] = graph_builder.CreateInputs<4>();
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_x = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto perm_tensor_weight = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto perm_tensor_o = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_x = es::Transpose(input_x, perm_x);
  auto transpose_weight = es::Transpose(input_weight, perm_tensor_weight);
  auto transpose_scale = es::Transpose(input_scale, perm_tensor_s);
  auto transpose_offset = es::Transpose(input_offset, perm_tensor_o);

  auto weight_quant = hasAntiQuantOffset
                          ? es::WeightQuantBatchMatmulV2(transpose_x, transpose_weight, transpose_scale, transpose_offset)
                          : es::WeightQuantBatchMatmulV2(transpose_x, transpose_weight, transpose_scale);

  auto graph = graph_builder.BuildAndReset({weight_quant});
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  pattern->CaptureTensor({*weight_quant.GetProducer(), 0});

  return std::move(pattern);
}

static PatternUniqPtr MakePatternTransposeScaleOffset(bool hasAntiQuantOffset) {
  auto graph_builder = es::EsGraphBuilder("WeightQuantQUantBatchMatmulV2TransposeScaleOffset");
  auto [input_x, input_weight, input_scale, input_offset] = graph_builder.CreateInputs<4>();
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_tensor_weight = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto perm_tensor_o = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_weight = es::Transpose(input_weight, perm_tensor_weight);
  auto transpose_scale = es::Transpose(input_scale, perm_tensor_s);
  auto transpose_offset = es::Transpose(input_offset, perm_tensor_o);

  auto weight_quant = hasAntiQuantOffset
                          ? es::WeightQuantBatchMatmulV2(input_x, transpose_weight, transpose_scale, transpose_offset)
                          : es::WeightQuantBatchMatmulV2(input_x, transpose_weight, transpose_scale);

  auto graph = graph_builder.BuildAndReset({weight_quant});
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  pattern->CaptureTensor({*weight_quant.GetProducer(), 0});

  return std::move(pattern);
}

static PatternUniqPtr MakePatternReshapeScaleOffset(bool hasAntiQuantOffset) {
  auto graph_builder = es::EsGraphBuilder("WeightQuantBatchMatmulV2ReshapeScaleOffset");
  auto [input_x, input_weight, input_scale, input_offset] = graph_builder.CreateInputs<4>();
  
  // 使用 CreateConst 创建 shape 常量（使用通配符形状 {-1, -1}）
  auto reshape_shape_val = std::vector<int64_t>({-1, -1});
  auto reshape_shape_scale = graph_builder.CreateConst(
      std::vector<int32_t>({-1, -1}), reshape_shape_val, DT_INT32, FORMAT_ND);
  auto reshape_shape_offset = graph_builder.CreateConst(
      std::vector<int32_t>({-1, -1}), reshape_shape_val, DT_INT32, FORMAT_ND);
  
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_tensor_weight = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_weight = es::Transpose(input_weight, perm_tensor_weight);

  auto reshape_scale = es::Reshape(input_scale, reshape_shape_scale);
  auto reshape_offset = es::Reshape(input_offset, reshape_shape_offset);
  auto weight_quant = hasAntiQuantOffset
                          ? es::WeightQuantBatchMatmulV2(input_x, transpose_weight, reshape_scale, reshape_offset)
                          : es::WeightQuantBatchMatmulV2(input_x, transpose_weight, reshape_scale);

  auto graph = graph_builder.BuildAndReset({weight_quant});
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  pattern->CaptureTensor({*weight_quant.GetProducer(), 0});

  return std::move(pattern);
}
                                                                                       
} // namespace

std::vector<PatternUniqPtr> WeightQuantBatchMatmulV2TransposeFusionPass::Patterns() {
  std::vector<PatternUniqPtr> patterns;
  // Pattern 1: Transpose(x) + Transpose(weight) + Transpose(scale) + Transpose(offset) -> WeightQuantBatchMatmulV2
  patterns.emplace_back(MakePatternTransposeXWeightScaleOffset(true));

  // Pattern 2: Transpose(x) + Transpose(weight) + Transpose(scale) -> WeightQuantBatchMatmulV2
  patterns.emplace_back(MakePatternTransposeXWeightScaleOffset(false));

  // Pattern 3: Transpose(weight) + Transpose(scale) + Transpose(offset) -> WeightQuantBatchMatmulV2
  patterns.emplace_back(MakePatternTransposeScaleOffset(true));

  // Pattern 4: Transpose(weight) + Transpose(scale) -> WeightQuantBatchMatmulV2
  patterns.emplace_back(MakePatternTransposeScaleOffset(false));

  // Pattern 5: Transpose(weight) + Reshape(scale) + Reshape(offset) -> WeightQuantBatchMatmulV2
  patterns.emplace_back(MakePatternReshapeScaleOffset(true));

  // Pattern 6: Transpose(weight) + Reshape(scale) + Reshape(offset) -> WeightQuantBatchMatmulV2
  patterns.emplace_back(MakePatternReshapeScaleOffset(false));

  // Pattern 7: Transpose(x) -> WeightQuantBatchMatmulV2
  patterns.emplace_back(MakePatternTransposeX());

  // Pattern 8: Transpose(weight) -> WeightQuantBatchMatmulV2
  patterns.emplace_back(MakePatternTransposeWeight());

  return patterns;
}

bool WeightQuantBatchMatmulV2TransposeFusionPass::MeetRequirements(
    const std::unique_ptr<MatchResult>& match_result) {
  OP_LOGD(kFusedOpType, "Enter MeetRequirements for WeightQuantBatchMatmulV2TransposeFusionPass");

  // Check platform
  if (!IsTargetPlatform()) {
    OP_LOGD(kFusedOpType, "Platform check failed");
    return false;
  }

  // Get subgraph inputs
  std::vector<SubgraphInput> subgraph_inputs;
  match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

  if (subgraph_inputs.size() < 3) {
    OP_LOGD(kFusedOpType, "Invalid number of inputs: %zu", subgraph_inputs.size());
    return false;
  }

  // Get subgraph outputs
  std::vector<SubgraphOutput> subgraph_outputs;
  match_result->ToSubgraphBoundary()->GetAllOutputs(subgraph_outputs);

  if (subgraph_outputs.empty()) {
    OP_LOGD(kFusedOpType, "No outputs found");
    return false;
  }

  // Check data types - get NodeIo from SubgraphInput
  auto x_input_node = subgraph_inputs[kXIndex].GetAllInputs().at(0);
  auto weight_input_node = subgraph_inputs[kWeightIndex].GetAllInputs().at(0);
  NodeIo output_node;
  if (subgraph_outputs[0].GetOutput(output_node) != SUCCESS) {
    OP_LOGD(kFusedOpType, "Failed to get output node");
    return false;
  }

  if (!CheckNodeDtype(x_input_node, weight_input_node, output_node)) {
    OP_LOGD(kFusedOpType, "Data type check failed");
    return false;
  }

  // Check shapes
  if (!CheckNodeShape(x_input_node, weight_input_node)) {
    OP_LOGD(kFusedOpType, "Shape check failed");
    return false;
  }

  return true;
}

std::unique_ptr<Graph> WeightQuantBatchMatmulV2TransposeFusionPass::Replacement(
    const std::unique_ptr<MatchResult>& match_result) {
  OP_LOGD(kFusedOpType, "Enter Replacement for WeightQuantBatchMatmulV2TransposeFusionPass");

  // Get subgraph inputs
  std::vector<SubgraphInput> subgraph_inputs;
  match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

  // Extract input information
  std::vector<Shape> input_shapes;
  std::vector<DataType> input_dtypes;
  std::vector<Format> input_formats;

  for (const auto& subgraph_input : subgraph_inputs) {
    auto match_node = subgraph_input.GetAllInputs().at(0);
    TensorDesc desc;
    match_node.node.GetInputDesc(match_node.index, desc);
    input_shapes.push_back(desc.GetShape());
    input_dtypes.push_back(desc.GetDataType());
    input_formats.push_back(desc.GetFormat());
  }

  // Build replacement graph
  auto replace_builder = es::EsGraphBuilder("replacement");

  auto r_input_x = replace_builder.CreateInput(
      kXIndex, "x", input_dtypes[kXIndex], input_formats[kXIndex], input_shapes[kXIndex].GetDims());
  auto r_input_weight = replace_builder.CreateInput(
      kWeightIndex, "weight", input_dtypes[kWeightIndex], input_formats[kWeightIndex],
      input_shapes[kWeightIndex].GetDims());
  auto r_input_scale = replace_builder.CreateInput(
      kAntiquantScaleIndex, "antiquant_scale", input_dtypes[kAntiquantScaleIndex], input_formats[kAntiquantScaleIndex],
      input_shapes[kAntiquantScaleIndex].GetDims());

  bool has_offset = input_shapes.size() > MIN_NODE_NUM;

  es::EsTensorHolder weight_quant;
  if (has_offset) {
      auto r_input_offset = replace_builder.CreateInput(
          kAntiquantOffsetIndex, "antiquant_offset", input_dtypes[kAntiquantOffsetIndex],
          input_formats[kAntiquantOffsetIndex], input_shapes[kAntiquantOffsetIndex].GetDims());
      weight_quant = es::WeightQuantBatchMatmulV2(r_input_x, r_input_weight, r_input_scale, r_input_offset);
  } else {
      weight_quant = es::WeightQuantBatchMatmulV2(r_input_x, r_input_weight, r_input_scale);
  }

  // 获取替换图的节点
  GNode weight_quant_node = *weight_quant.GetProducer();

  // 处理转置属性
  if (!ProcessTransposeAttributes(match_result, subgraph_inputs, weight_quant_node)) {
    OP_LOGE(kFusedOpType, "process transpose attributes failed");
    return nullptr;
  }

  // Build replacement graph
  auto replace_graph = replace_builder.BuildAndReset({weight_quant});

  // Infer shape
  if (InferShape(replace_graph, subgraph_inputs) != SUCCESS) {
    OP_LOGE(kFusedOpType, "InferShape for replacement failed");
    return nullptr;
  }

  return std::move(replace_graph);
}

// Register the fusion pass
REG_FUSION_PASS(WeightQuantBatchMatmulV2TransposeFusionPass).Stage(CustomPassStage::kCompatibleInherited);

bool WeightQuantBatchMatmulV2TransposeNZFusionPass::MeetRequirements(
    const std::unique_ptr<MatchResult>& match_result) {
  OP_LOGD(kFusedOpTypeNZ, "Enter MeetRequirements for WeightQuantBatchMatmulV2TransposeNZFusionPass");

  // Check platform info
  PlatformInfo platform_info;
  OptionalInfo optional_info;
  if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS) {
    OP_LOGW(kFusedOpTypeNZ, "Get platform info failed");
    return false;
  }

  bool support_l0c2out = platform_info.ai_core_intrinsic_dtype_map.find("Intrinsic_fix_pipe_ub2out") !=
                    platform_info.ai_core_intrinsic_dtype_map.end();
  if (!support_l0c2out) {
    OP_LOGD(kFusedOpTypeNZ, "Platform does not support l0c2out");
    return false;
  }

  // Call parent class MeetRequirements
  return WeightQuantBatchMatmulV2TransposeFusionPass::MeetRequirements(match_result);
}

// Register the NZ fusion pass
REG_FUSION_PASS(WeightQuantBatchMatmulV2TransposeNZFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops

matmul/weight_quant_batch_matmul_v2/op_graph/fusion_pass/weight_quant_batch_matmul_v2_transpose_fusion_pass.h
/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2023. All rights reserved.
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
 * \file weight_quant_batch_matmul_v2_transpose_fusion_pass.h
 * \brief weight_quant_batch_matmul_v2_transpose fusion pass (pattern-based)
 */
#ifndef NN_WEIGHT_QUANT_BATCH_MATMUL_V2_TRANSPOSE_FUSION_PASS_H
#define NN_WEIGHT_QUANT_BATCH_MATMUL_V2_TRANSPOSE_FUSION_PASS_H

#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ops {
using namespace ge;
using namespace fusion;

class __attribute__((visibility("default"))) WeightQuantBatchMatmulV2TransposeFusionPass : public PatternFusionPass {
 protected:
  std::vector<PatternUniqPtr> Patterns() override;
  bool MeetRequirements(const std::unique_ptr<MatchResult>& match_result) override;
  std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult>& match_result) override;
};

class __attribute__((visibility("default"))) WeightQuantBatchMatmulV2TransposeNZFusionPass : public WeightQuantBatchMatmulV2TransposeFusionPass {
 protected:
  bool MeetRequirements(const std::unique_ptr<MatchResult>& match_result) override;
};

} // namespace ops

#endif // NN_WEIGHT_QUANT_BATCH_MATMUL_V2_TRANSPOSE_FUSION_PASS_H

matmul/weight_quant_batch_matmul_v2/op_graph/reshape_proto.h
/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
 * \file reshape_proto.h
 * \brief
 */
#ifndef RESHAPE_PROTO_H_
#define RESHAPE_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
*@brief Reshapes a tensor. Only the tensor shape is changed, without changing the data. \n

*@par Inputs:
*@li x: A tensor. All data types are supported. \n
*@li shape: A tensor. Must be one of the following types: int32, int64. Defines the shape of the output tensor. \n

*@par Attributes:
*@li axis: An optional int32 or int64. The first dimension to reshape. Defaults to "0".
*@li num_axes: An optional int32 or int64. The extent of the reshape. Defaults to "-1". \n

*@par Outputs:
*y: A tensor. The same type as input x. \n

*@attention Constraints:
*This operator cannot be directly called by the acllopExecute API. \n

*@par Third-party framework compatibility
*@li Compatible with the TensorFlow operator Reshape.
*@li Compatible with the Caffe operator Reshape.
*/
REG_OP(Reshape)
    .INPUT(x, TensorType::ALL())
    .INPUT(shape, TensorType({DT_INT32, DT_INT64}))
    .OUTPUT(y, TensorType::ALL())
    .ATTR(axis, Int, 0)
    .ATTR(num_axes, Int, -1)
    .OP_END_FACTORY_REG(Reshape)
} // namespace ge
#endif // RESHAPE_PROTO_H_

matmul/weight_quant_batch_matmul_v2/tests/ut/op_graph/CMakeLists.txt
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/
file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(UT_TEST_ALL OR OP_GRAPH_UT)
    message("zxx ${OP_GRAPH_MODULE_NAME}")
    add_modules_ut_sources(HOSTNAME ${OP_GRAPH_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
endif()

matmul/weight_quant_batch_matmul_v2/tests/ut/op_graph/test_weight_quant_batch_matmul_v2_transpose_fusion_pass.cpp

/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2023. All rights reserved.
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

#include <iostream>
#include <vector>
#include <gtest/gtest.h>

#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "../../../op_graph/fusion_pass/weight_quant_batch_matmul_v2_transpose_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace ops;

class WeightQuantBatchMatmulV2TransposeFusionPassTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    // Set platform info for l0c2out support
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float16"};
    platformInfo.str_info.short_soc_version = "soc_version";
    optiCompilationInfo.soc_version = "soc_version";
    fe::PlatformInfoManager::Instance().platform_info_map_["soc_version"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
  }

  static void TearDownTestCase() {
    fe::PlatformInfoManager::Instance().platform_info_map_.clear();
  }

  static void InferShapeForTest(
      DataType x_dtype,
      Shape& shape_x, Shape& shape_weight, Shape& shape_scale, Shape* shape_offset,
      es::EsTensorHolder& data_x, es::EsTensorHolder& data_weight,
      es::EsTensorHolder& data_scale, es::EsTensorHolder* data_offset,
      es::EsTensorHolder* transpose_x = nullptr,
      es::EsTensorHolder* transpose_w = nullptr,
      es::EsTensorHolder* transpose_s = nullptr,
      es::EsTensorHolder* transpose_o = nullptr,
      es::EsTensorHolder* weight_quant = nullptr) {
    // data_x - always set both dtype and shape
    TensorDesc data_x_output_desc;
    data_x.GetProducer()->GetOutputDesc(0, data_x_output_desc);
    data_x_output_desc.SetDataType(x_dtype);
    data_x_output_desc.SetShape(shape_x);
    data_x.GetProducer()->UpdateOutputDesc(0, data_x_output_desc);

    // data_weight
    TensorDesc data_weight_output_desc;
    data_weight.GetProducer()->GetOutputDesc(0, data_weight_output_desc);
    data_weight_output_desc.SetDataType(DT_INT8);
    data_weight_output_desc.SetShape(shape_weight);
    data_weight.GetProducer()->UpdateOutputDesc(0, data_weight_output_desc);

    // data_scale
    TensorDesc data_scale_output_desc;
    data_scale.GetProducer()->GetOutputDesc(0, data_scale_output_desc);
    data_scale_output_desc.SetDataType(DT_BF16);
    data_scale_output_desc.SetShape(shape_scale);
    data_scale.GetProducer()->UpdateOutputDesc(0, data_scale_output_desc);

    // data_offset
    if (data_offset != nullptr) {
      TensorDesc data_offset_output_desc;
      data_offset->GetProducer()->GetOutputDesc(0, data_offset_output_desc);
      data_offset_output_desc.SetDataType(DT_BF16);
      data_offset_output_desc.SetShape(*shape_offset);
      data_offset->GetProducer()->UpdateOutputDesc(0, data_offset_output_desc);
    }

    // transpose_x (optional)
    if (transpose_x != nullptr) {
      TensorDesc transpose_x_input_0_desc;
      transpose_x->GetProducer()->GetInputDesc(0, transpose_x_input_0_desc);
      transpose_x_input_0_desc.SetDataType(x_dtype);
      transpose_x_input_0_desc.SetShape(shape_x);
      transpose_x->GetProducer()->UpdateInputDesc(0, transpose_x_input_0_desc);
      TensorDesc transpose_x_output_desc;
      transpose_x->GetProducer()->UpdateOutputDesc(0, transpose_x_output_desc);
      transpose_x_output_desc.SetDataType(x_dtype);
      transpose_x_output_desc.SetShape(shape_x);
      transpose_x->GetProducer()->UpdateOutputDesc(0, transpose_x_output_desc);
    }

    // transpose_w (optional)
    if (transpose_w != nullptr) {
      TensorDesc transpose_w_input_0_desc;
      transpose_w->GetProducer()->GetInputDesc(0, transpose_w_input_0_desc);
      transpose_w_input_0_desc.SetDataType(DT_INT8);
      transpose_w_input_0_desc.SetShape(shape_weight);
      transpose_w->GetProducer()->UpdateInputDesc(0, transpose_w_input_0_desc);
      TensorDesc transpose_w_output_desc;
      transpose_w->GetProducer()->UpdateOutputDesc(0, transpose_w_output_desc);
      transpose_w_output_desc.SetDataType(DT_INT8);
      transpose_w_output_desc.SetShape(shape_weight);
      transpose_w->GetProducer()->UpdateOutputDesc(0, transpose_w_output_desc);
    }

    // transpose_s (optional)
    if (transpose_s != nullptr) {
      TensorDesc transpose_s_input_0_desc;
      transpose_s->GetProducer()->GetInputDesc(0, transpose_s_input_0_desc);
      transpose_s_input_0_desc.SetDataType(DT_BF16);
      transpose_s_input_0_desc.SetShape(shape_scale);
      transpose_s->GetProducer()->UpdateInputDesc(0, transpose_s_input_0_desc);
      TensorDesc transpose_s_output_desc;
      transpose_s->GetProducer()->UpdateOutputDesc(0, transpose_s_output_desc);
      transpose_s_output_desc.SetDataType(DT_BF16);
      transpose_s_output_desc.SetShape(shape_scale);
      transpose_s->GetProducer()->UpdateOutputDesc(0, transpose_s_output_desc);
    }

    // transpose_o (optional)
    if (transpose_o != nullptr) {
      TensorDesc transpose_o_input_0_desc;
      transpose_o->GetProducer()->GetInputDesc(0, transpose_o_input_0_desc);
      transpose_o_input_0_desc.SetDataType(DT_BF16);
      transpose_o_input_0_desc.SetShape(*shape_offset);
      transpose_o->GetProducer()->UpdateInputDesc(0, transpose_o_input_0_desc);
      TensorDesc transpose_o_output_desc;
      transpose_o->GetProducer()->UpdateOutputDesc(0, transpose_o_output_desc);
      transpose_o_output_desc.SetDataType(DT_BF16);
      transpose_o_output_desc.SetShape(*shape_offset);
      transpose_o->GetProducer()->UpdateOutputDesc(0, transpose_o_output_desc);
    }

    // weight_quant (optional - for tests that don't have this node)
    if (weight_quant != nullptr) {
      // weight_quant input 0
      TensorDesc weight_quant_input_0_desc;
      weight_quant->GetProducer()->GetInputDesc(0, weight_quant_input_0_desc);
      weight_quant_input_0_desc.SetDataType(x_dtype);
      weight_quant_input_0_desc.SetShape(shape_x);
      weight_quant->GetProducer()->UpdateInputDesc(0, weight_quant_input_0_desc);

      // weight_quant input 1
      TensorDesc weight_quant_input_1_desc;
      weight_quant->GetProducer()->GetInputDesc(1, weight_quant_input_1_desc);
      weight_quant_input_1_desc.SetDataType(DT_INT8);
      weight_quant_input_1_desc.SetShape(shape_weight);
      weight_quant->GetProducer()->UpdateInputDesc(1, weight_quant_input_1_desc);

      // weight_quant input 2
      TensorDesc weight_quant_input_2_desc;
      weight_quant->GetProducer()->GetInputDesc(2, weight_quant_input_2_desc);
      weight_quant_input_2_desc.SetDataType(DT_BF16);
      weight_quant_input_2_desc.SetShape(shape_scale);
      weight_quant->GetProducer()->UpdateInputDesc(2, weight_quant_input_2_desc);

      // weight_quant input 3
      if (data_offset != nullptr) {
        TensorDesc weight_quant_input_3_desc;
        weight_quant->GetProducer()->GetInputDesc(3, weight_quant_input_3_desc);
        weight_quant_input_3_desc.SetDataType(DT_BF16);
        weight_quant_input_3_desc.SetShape(*shape_offset);
        weight_quant->GetProducer()->UpdateInputDesc(3, weight_quant_input_3_desc);
      }
      // weight_quant output - always set both dtype and shape
      TensorDesc weight_quant_output_desc;
      weight_quant->GetProducer()->GetOutputDesc(0, weight_quant_output_desc);
      weight_quant_output_desc.SetDataType(x_dtype);
      weight_quant_output_desc.SetShape(shape_x);
      weight_quant->GetProducer()->UpdateOutputDesc(0, weight_quant_output_desc);
    }
  }
};

TEST_F(WeightQuantBatchMatmulV2TransposeFusionPassTest, weight_quant_batchmatmul_v2_with_x_transpose) {
  auto graph_builder = es::EsGraphBuilder("weight_quant_batchmatmul_v2_with_x_transpose");

  // Create input nodes
  auto x_ori_shape = std::vector<int64_t>({-1, -1});
  auto weight_ori_shape = std::vector<int64_t>({-1, -1});
  auto scale_ori_shape = std::vector<int64_t>({-1, -1});
  auto offset_ori_shape = std::vector<int64_t>({-1, -1});
  Shape shape_x(x_ori_shape);
  Shape shape_weight(weight_ori_shape);
  Shape shape_scale(scale_ori_shape);
  Shape shape_offset(offset_ori_shape);

  auto data_x = graph_builder.CreateInput(0, "data_x", DT_BF16, FORMAT_ND, x_ori_shape);
  auto data_weight = graph_builder.CreateInput(1, "data_weight", DT_INT8, FORMAT_ND, weight_ori_shape);
  auto data_scale = graph_builder.CreateInput(2, "data_scale", DT_BF16, FORMAT_ND, scale_ori_shape);
  auto data_offset = graph_builder.CreateInput(3, "data_offset", DT_BF16, FORMAT_ND, offset_ori_shape);

  // Create transpose permutation
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  // Note: ES graph builder will handle constant data internally

  // Create transpose_x node
  auto transpose_x = es::Transpose(data_x, perm_tensor);

  // Create WeightQuantBatchMatmulV2 node with transpose_x=false, transpose_weight=false
  auto weight_quant = es::WeightQuantBatchMatmulV2(transpose_x, data_weight, data_scale, data_offset);
  bool trans_x = false;
  bool trans_weight = false;
  weight_quant.GetProducer()->SetAttr("transpose_x", trans_x);
  weight_quant.GetProducer()->SetAttr("transpose_weight", trans_weight);
  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});
  // Set node shapes manually
  InferShapeForTest(DT_BF16, shape_x, shape_weight, shape_scale, &shape_offset,
                  data_x, data_weight, data_scale, &data_offset,
                  &transpose_x,  // transpose_x
                  nullptr,       // transpose_w
                  nullptr,       // transpose_s
                  nullptr,       // transpose_o
                  &weight_quant);

  // Run pass
  CustomPassContext pass_context;
  WeightQuantBatchMatmulV2TransposeFusionPass pass;
  Status status = pass.Run(graph, pass_context);

  EXPECT_EQ(status, SUCCESS);

  // Verify transpose_x was eliminated
  bool find_transpose = false;
  for (auto node : graph->GetAllNodes()) {
    AscendString type;
    node.GetType(type);
    if (type == "Transpose") {
      find_transpose = true;
      break;
    }
  }
  EXPECT_EQ(find_transpose, false);
}

TEST_F(WeightQuantBatchMatmulV2TransposeFusionPassTest, weight_quant_batchmatmul_v2_with_weight_transpose) {
  auto graph_builder = es::EsGraphBuilder("weight_quant_batchmatmul_v2_with_weight_transpose");

  // Create input nodes
  auto x_ori_shape = std::vector<int64_t>({-1, -1});
  auto weight_ori_shape = std::vector<int64_t>({-1, -1});
  auto scale_ori_shape = std::vector<int64_t>({-1, -1});
  auto offset_ori_shape = std::vector<int64_t>({-1, -1});
  Shape shape_x(x_ori_shape);
  Shape shape_weight(weight_ori_shape);
  Shape shape_scale(scale_ori_shape);
  Shape shape_offset(offset_ori_shape);

  auto data_x = graph_builder.CreateInput(0, "data_x", DT_BF16, FORMAT_ND, x_ori_shape);
  auto data_weight = graph_builder.CreateInput(1, "data_weight", DT_INT8, FORMAT_ND, weight_ori_shape);
  auto data_scale = graph_builder.CreateInput(2, "data_scale", DT_BF16, FORMAT_ND, scale_ori_shape);
  auto data_offset = graph_builder.CreateInput(3, "data_offset", DT_BF16, FORMAT_ND, offset_ori_shape);

  // Create transpose permutation
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);

  // Create transpose_w node
  auto transpose_w = es::Transpose(data_weight, perm_tensor);

  // Create transpose_s node
  auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_s = es::Transpose(data_scale, perm_tensor_s);

  // Create transpose_o node
  auto perm_tensor_o = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_o = es::Transpose(data_offset, perm_tensor_o);

  // Create WeightQuantBatchMatmulV2 node with transpose_x=false, transpose_weight=false
  auto weight_quant = es::WeightQuantBatchMatmulV2(data_x, transpose_w, transpose_s, transpose_o);
  bool trans_x = false;
  bool trans_weight = false;
  weight_quant.GetProducer()->SetAttr("transpose_x", trans_x);
  weight_quant.GetProducer()->SetAttr("transpose_weight", trans_weight);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Set node shapes manually
  InferShapeForTest(DT_BF16, shape_x, shape_weight, shape_scale, &shape_offset,
                  data_x, data_weight, data_scale, &data_offset,
                  nullptr,       // transpose_x
                  &transpose_w,  // transpose_w
                  &transpose_s,  // transpose_s
                  &transpose_o,  // transpose_o
                  &weight_quant);

  // Run pass
  CustomPassContext pass_context;
  WeightQuantBatchMatmulV2TransposeFusionPass pass;
  Status status = pass.Run(graph, pass_context);

  EXPECT_EQ(status, SUCCESS);

  // Verify transpose nodes were eliminated
  bool find_transpose = false;
  for (auto node : graph->GetAllNodes()) {
    AscendString type;
    node.GetType(type);
    if (type == "Transpose") {
      find_transpose = true;
      break;
    }
  }
  EXPECT_EQ(find_transpose, false);
}

TEST_F(WeightQuantBatchMatmulV2TransposeFusionPassTest, weight_quant_batchmatmul_v2_with_x_weight_transpose) {
  auto graph_builder = es::EsGraphBuilder("weight_quant_batchmatmul_v2_with_x_weight_transpose");

  // Create input nodes
  auto x_ori_shape = std::vector<int64_t>({-1, -1});
  auto weight_ori_shape = std::vector<int64_t>({-1, -1});
  auto scale_ori_shape = std::vector<int64_t>({-1, -1});
  auto offset_ori_shape = std::vector<int64_t>({-1, -1});

  auto data_x = graph_builder.CreateInput(0, "data_x", DT_BF16, FORMAT_ND, x_ori_shape);
  auto data_weight = graph_builder.CreateInput(1, "data_weight", DT_INT8, FORMAT_ND, weight_ori_shape);
  auto data_scale = graph_builder.CreateInput(2, "data_scale", DT_BF16, FORMAT_ND, scale_ori_shape);
  auto data_offset = graph_builder.CreateInput(3, "data_offset", DT_BF16, FORMAT_ND, offset_ori_shape);

  // Create transpose permutation
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);

  // Create transpose_x node
  auto transpose_x = es::Transpose(data_x, perm_tensor);

  // Create transpose_w node
  auto perm_tensor_w = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_w = es::Transpose(data_weight, perm_tensor_w);

  // Create transpose_s node
  auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_s = es::Transpose(data_scale, perm_tensor_s);

  // Create transpose_o node
  auto perm_tensor_o = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_o = es::Transpose(data_offset, perm_tensor_o);

  // Create WeightQuantBatchMatmulV2 node with transpose_x=false, transpose_weight=false
  auto weight_quant = es::WeightQuantBatchMatmulV2(transpose_x, transpose_w, transpose_s, transpose_o);
  bool trans_x = false;
  bool trans_weight = false;
  weight_quant.GetProducer()->SetAttr("transpose_x", trans_x);
  weight_quant.GetProducer()->SetAttr("transpose_weight", trans_weight);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Set node shapes manually
  Shape shape_x(x_ori_shape);
  Shape shape_weight(weight_ori_shape);
  Shape shape_scale(scale_ori_shape);
  Shape shape_offset(offset_ori_shape);

  InferShapeForTest(DT_BF16, shape_x, shape_weight, shape_scale, &shape_offset,
                  data_x, data_weight, data_scale, &data_offset,
                  &transpose_x,  // transpose_x
                  &transpose_w,  // transpose_w
                  &transpose_s,  // transpose_s
                  &transpose_o,  // transpose_o
                  &weight_quant);

  // Run pass
  CustomPassContext pass_context;
  WeightQuantBatchMatmulV2TransposeFusionPass pass;
  Status status = pass.Run(graph, pass_context);

  EXPECT_EQ(status, SUCCESS);

  // Verify transpose nodes were eliminated
  bool find_transpose = false;
  for (auto node : graph->GetAllNodes()) {
    AscendString type;
    node.GetType(type);
    if (type == "Transpose") {
      find_transpose = true;
      break;
    }
  }
  EXPECT_EQ(find_transpose, false);
}

TEST_F(WeightQuantBatchMatmulV2TransposeFusionPassTest, weight_quant_batchmatmul_v2_with_weight_transpose_antiquant_reshape) {
  int64_t m = 32;
  int64_t k = 128;
  int64_t n = 256;

  auto x_ori_shape = std::vector<int64_t>({m, k});
  auto weight_ori_shape = std::vector<int64_t>({n, k});
  auto scale_ori_shape = std::vector<int64_t>({n, 1});
  auto offset_ori_shape = std::vector<int64_t>({n, 1});

  auto graph_builder = es::EsGraphBuilder("weight_quant_batchmatmul_v2_with_weight_transpose_antiquant_reshape");

  auto data_x = graph_builder.CreateInput(0, "data_x", DT_BF16, FORMAT_ND, x_ori_shape);
  auto data_weight = graph_builder.CreateInput(1, "data_weight", DT_INT8, FORMAT_ND, weight_ori_shape);
  auto data_scale = graph_builder.CreateInput(2, "data_scale", DT_BF16, FORMAT_ND, scale_ori_shape);
  auto data_offset = graph_builder.CreateInput(3, "data_offset", DT_BF16, FORMAT_ND, offset_ori_shape);

  // Create transpose_w node
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_tensor_w = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_w = es::Transpose(data_weight, perm_tensor_w);

  // Create reshape for scale
  auto reshape_shape_scale = std::vector<int64_t>({1, n});
  auto reshape_tensor_scale = graph_builder.CreateConst(std::vector<int32_t>({1, n}), reshape_shape_scale, DT_INT32, FORMAT_ND);
  auto reshape_scale = es::Reshape(data_scale, reshape_tensor_scale);

  // Create reshape for offset
  auto reshape_tensor_offset = graph_builder.CreateConst(std::vector<int32_t>({1, n}), reshape_shape_scale, DT_INT32, FORMAT_ND);
  auto reshape_offset = es::Reshape(data_offset, reshape_tensor_offset);

  // Create WeightQuantBatchBatchMatmulV2 node with transpose_x=false, transpose_weight=false
  auto weight_quant = es::WeightQuantBatchMatmulV2(data_x, transpose_w, reshape_scale, reshape_offset);
  bool trans_x = false;
  bool trans_weight = false;
  weight_quant.GetProducer()->SetAttr("transpose_x", trans_x);
  weight_quant.GetProducer()->SetAttr("transpose_weight", trans_weight);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Set basic node shapes to avoid dimension 0 error
  Shape shape_x(x_ori_shape);
  Shape shape_weight(weight_ori_shape);
  Shape shape_scale(scale_ori_shape);
  Shape shape_offset(offset_ori_shape);

  InferShapeForTest(DT_BF16, shape_x, shape_weight, shape_scale, &shape_offset,
                  data_x, data_weight, data_scale, &data_offset,
                  nullptr,       // transpose_x
                  &transpose_w,  // transpose_w
                  nullptr,       // transpose_s (uses reshape)
                  nullptr,       // transpose_o (uses reshape)
                  &weight_quant);

  // Run pass
  CustomPassContext pass_context;
  WeightQuantBatchMatmulV2TransposeFusionPass pass;
  Status status = pass.Run(graph, pass_context);

  EXPECT_EQ(status, SUCCESS);

  // Verify transpose and reshape nodes were eliminated
  bool find_transpose_or_reshape = false;
  for (auto node : graph->GetAllNodes()) {
    AscendString type;
    node.GetType(type);
    if (type == "Transpose" || type == "Reshape") {
      find_transpose_or_reshape = true;
      break;
    }
  }
  EXPECT_EQ(find_transpose_or_reshape, false);
}

TEST_F(WeightQuantBatchMatmulV2TransposeFusionPassTest, weight_quant_batchmatmul_v2_with_weight_nz_transpose) {
  auto x_ori_shape = std::vector<int64_t>({-1, -1});
  auto weight_ori_shape = std::vector<int64_t>({-1, -1});
  auto scale_ori_shape = std::vector<int64_t>({-1, -1});
  auto offset_ori_shape = std::vector<int64_t>({-1, -1});

  auto graph_builder = es::EsGraphBuilder("weight_quant_batchmatmul_v2_with_weight_nz_transpose");

  auto data_x = graph_builder.CreateInput(0, "data_x", DT_BF16, FORMAT_ND, x_ori_shape);
  auto data_weight = graph_builder.CreateInput(1, "data_weight", DT_INT8, FORMAT_ND, weight_ori_shape);
  auto data_scale = graph_builder.CreateInput(2, "data_scale", DT_BF16, FORMAT_ND, scale_ori_shape);
  auto data_offset = graph_builder.CreateInput(3, "data_offset", DT_BF16, FORMAT_ND, offset_ori_shape);

  // Create transpose permutation
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_tensor_w = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_w = es::Transpose(data_weight, perm_tensor_w);

  // Create transpose_s node
  auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_s = es::Transpose(data_scale, perm_tensor_s);

  // Create transpose_o node
  auto perm_tensor_o = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_o = es::Transpose(data_offset, perm_tensor_o);

  // Create WeightQuantBatchMatmulV2 node with transpose_x=false, (NZ format)
  auto weight_quant = es::WeightQuantBatchMatmulV2(data_x, transpose_w, transpose_s, transpose_o);
  bool trans_x = false;
  bool trans_weight = false;
  weight_quant.GetProducer()->SetAttr("transpose_x", trans_x);
  weight_quant.GetProducer()->SetAttr("transpose_weight", trans_weight);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Set node shapes manually
  Shape shape_x(x_ori_shape);
  Shape shape_weight(weight_ori_shape);
  Shape shape_scale(scale_ori_shape);
  Shape shape_offset(offset_ori_shape);

  InferShapeForTest(DT_BF16, shape_x, shape_weight, shape_scale, &shape_offset,
                  data_x, data_weight, data_scale, &data_offset,
                  nullptr,       // transpose_x
                  &transpose_w,  // transpose_w
                  &transpose_s,  // transpose_s
                  &transpose_o,  // transpose_o
                  &weight_quant);

  // Run pass
  CustomPassContext pass_context;
  WeightQuantBatchMatmulV2TransposeFusionPass pass;
  Status status = pass.Run(graph, pass_context);

  EXPECT_EQ(status, SUCCESS);

  // Verify transpose nodes were eliminated
  bool find_transpose = false;
  for (auto node : graph->GetAllNodes()) {
    AscendString type;
    node.GetType(type);
    if (type == "Transpose") {
      find_transpose = true;
      break;
    }
  }
  EXPECT_EQ(find_transpose, false);
}


TEST_F(WeightQuantBatchMatmulV2TransposeFusionPassTest, weight_quant_batchmatmul_v2_without_offset) {
  auto x_ori_shape = std::vector<int64_t>({-1, -1});
  auto weight_ori_shape = std::vector<int64_t>({-1, -1});
  auto scale_ori_shape = std::vector<int64_t>({-1, -1});

  auto graph_builder = es::EsGraphBuilder("weight_quant_batchmatmul_v2_without_offset");

  auto data_x = graph_builder.CreateInput(0, "data_x", DT_BF16, FORMAT_ND, x_ori_shape);
  auto data_weight = graph_builder.CreateInput(1, "data_weight", DT_INT8, FORMAT_ND, weight_ori_shape);
  auto data_scale = graph_builder.CreateInput(2, "data_scale", DT_BF16, FORMAT_ND, scale_ori_shape);

  // Create transpose permutation
  auto perm_shape = std::vector<int64_t>({2});
  auto perm_tensor_w = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_w = es::Transpose(data_weight, perm_tensor_w);

  // Create transpose_s node
  auto perm_tensor_s = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
  auto transpose_s = es::Transpose(data_scale, perm_tensor_s);

  // Create WeightQuantBatchMatmulV2 node with transpose_x=false, (NZ format)
  auto weight_quant = es::WeightQuantBatchMatmulV2(data_x, transpose_w, transpose_s);
  bool trans_x = false;
  bool trans_weight = false;
  weight_quant.GetProducer()->SetAttr("transpose_x", trans_x);
  weight_quant.GetProducer()->SetAttr("transpose_weight", trans_weight);

  std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({weight_quant});

  // Set node shapes manually
  Shape shape_x(x_ori_shape);
  Shape shape_weight(weight_ori_shape);
  Shape shape_scale(scale_ori_shape);

  InferShapeForTest(DT_BF16, shape_x, shape_weight, shape_scale, nullptr,
                  data_x, data_weight, data_scale, nullptr,
                  nullptr,       // transpose_x
                  &transpose_w,  // transpose_w
                  &transpose_s,  // transpose_s
                  nullptr,  // transpose_o
                  &weight_quant);

  // Run pass
  CustomPassContext pass_context;
  WeightQuantBatchMatmulV2TransposeFusionPass pass;
  Status status = pass.Run(graph, pass_context);

  EXPECT_EQ(status, SUCCESS);

  // Verify transpose nodes were eliminated
  bool find_transpose = false;
  for (auto node : graph->GetAllNodes()) {
    AscendString type;
    node.GetType(type);
    if (type == "Transpose") {
      find_transpose = true;
      break;
    }
  }
  EXPECT_EQ(find_transpose, false);

  fe::PlatformInfoManager::Instance().platform_info_map_.clear();
}

