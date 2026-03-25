# 基于改图接口实现Pass - 学习笔记

## 一、概述

Graph的修改功能主要支持两种调用方式：
1. **直接调用接口**：在构建完Graph后，直接调用改图接口，适用于简单、一次性修改场景
2. **自定义Pass方式**（推荐）：将改图函数封装为自定义Pass，通过REGISTER_CUSTOM_PASS宏注册，编译为动态库插件，在图优化流程的指定阶段被调用

## 二、核心概念

### 1. 自定义Pass注册

```cpp
#include "register_custom_pass.h"

// 用户自定义改图函数
Status CustomPassFunc(GraphPtr &graph, CustomPassContext &custom_context) {
    // 此处定义图修改具体行为
    return GRAPH_SUCCESS;
}

// 改图Pass注册
REGISTER_CUSTOM_PASS("pass_name")
    .CustomPassFn(CustomPassFunc)
    .Stage(CustomPassStage::kBeforeInferShape);
```

### 2. 关键参数说明

- **Status**: 成功返回ge::GRAPH_SUCCESS，失败返回小于0的值
- **CustomPassFunc**: 自定义Pass的入口函数
- **graph**: 要修改的图，类型为GraphPtr
- **custom_context**: CustomPassContext类对象，提供上下文方法
- **REGISTER_CUSTOM_PASS**: 注册自定义Pass，"pass_name"可任意命名
- **CustomPassFn**: 自定义Pass的执行函数
- **Stage**: 指定Pass执行阶段

### 3. 执行阶段

- `CustomPassStage::kBeforeInferShape`: 在InferShape之前执行
- `CustomPassStage::kAfterInferShape`: 在InferShape之后执行
- `CustomPassStage::kAfterBuiltinFusionPass`: 在内置融合Pass之后执行

## 三、开发步骤（以MatMul+Add融合为GEMM为例）

### 步骤1: 包含头文件

```cpp
#include <iostream>
#include "register_custom_pass.h"
#include "all_ops.h"
// 如果使用Ascend C自定义了算子
#include "${INSTALL_DIR}/opp/vendors/<customize>/op_proto/inc/op_proto.h"
```

### 步骤2: 查找节点

```cpp
bool FindNodes(GraphPtr &graph, GNode &src_node, GNode &dst_node) {
    auto all_nodes = graph->GetAllNodes();
    for (auto &node: all_nodes) {
        AscendString node_name;
        auto ret = node.GetName(node_name);
        if (node_name == "matmul") {
            src_node = node;
        } else if (node_name == "add") {
            dst_node = node;
        }
    }
    return (find_src_node && find_dst_node);
}
```

### 步骤3: 检查节点连接关系

```cpp
bool CheckNodesHaveEdge(GraphPtr &graph, const GNode &src_node, const GNode &dst_node) {
    for (auto &[out_node, _]: src_node.GetOutDataNodesAndPortIndexs(0)) {
        AscendString node_name;
        auto ret = out_node->GetName(node_name);
        if (node_name == "add") {
            return true;
        }
    }
    return false;
}
```

### 步骤4: 创建新节点

```cpp
void CreateGEMMNode(GraphPtr &graph, const GNode &src_node, GNode &node_gemm) {
    // 获取属性
    bool transpose_a = false;
    bool transpose_b = false;
    src_node.GetAttr("transpose_a", transpose_a);
    src_node.GetAttr("transpose_b", transpose_b);
    
    // 创建常量节点
    constexpr float kValue1 = 1;
    TensorDesc alpha_desc(ge::Shape({1}), FORMAT_ND, DT_FLOAT);
    Tensor alpha_tensor(alpha_desc, reinterpret_cast<const uint8_t*>(&kValue1), sizeof(float));
    auto alpha = op::Const("alpha").set_attr_value(alpha_tensor);
    
    // 创建GEMM节点
    auto gemm = op::GEMM("gemm");
    gemm.set_attr_transpose_a(transpose_a)
        .set_attr_transpose_b(transpose_b);
    
    // 添加到图中
    auto node_alpha = graph->AddNodeByOp(alpha);
    node_gemm = graph->AddNodeByOp(gemm);
    
    // 建立连接
    graph->AddDataEdge(node_alpha, 0, node_gemm, 3);
}
```

### 步骤5: 添加输入输出连接

```cpp
bool AddInputsAndOutputs(GraphPtr &graph, const GNode &src_node, 
                         const GNode &dst_node, GNode &node_gemm) {
    // 获取输入节点
    auto [a, a_output_index] = src_node.GetInDataNodesAndPortIndexs(0);
    auto [b, b_output_index] = src_node.GetInDataNodesAndPortIndexs(1);
    
    // 建立数据边
    graph->AddDataEdge(*a, a_output_index, node_gemm, 0);
    graph->AddDataEdge(*b, b_output_index, node_gemm, 1);
    
    // 更新输入/输出描述信息
    TensorDesc input_desc_a;
    src_node.GetInputDesc(0, input_desc_a);
    node_gemm.UpdateInputDesc(0, input_desc_a);
    
    TensorDesc output_desc_y;
;
    dst_node.GetOutputDesc(0, output_desc_y);
    node_gemm.UpdateOutputDesc(0, output_desc_y);
    
    return true;
}
```

### 步骤6: 删除旧节点和边

```cpp
void RemoveOldNodesEdgesAndAddGemmOutput(GraphPtr &graph, 
                                         GNode &src_node, 
                                         GNode &dst_node, 
                                         GNode &node_gemm) {
    vector<GNode> node_vec{src_node, dst_node};
    
    // 删除旧节点的所有输入边
    for (auto &node: node_vec) {
        for (size_t i = 0; i < node.GetInputsSize(); ++i) {
            auto [in_node, in_id] = node.GetInDataNodesAndPortIndexs(i);
            if (in_node != nullptr) {
                graph->RemoveEdge(*in_node, in_id, node, i);
            }
        }
    }
    
    // 把旧节点的输出边改为连接到新节点
    for (auto &[out_node, out_id]: dst_node.GetOutDataNodesAndPortIndexs(0)) {
        if (out_node != nullptr) {
            graph->RemoveEdge(dst_node, 0, *out_node, out_id);
            graph->AddDataEdge(node_gemm, 0, *out_node, out_id);
        }
    }
    
    // 删除旧节点
    for (auto &node: node_vec) {
        graph->RemoveNode(node);
    }
}
```

### 步骤7: 注册Pass

```cpp
graphStatus FuseMatMulAndAddPass(GraphPtr &graph, CustomPassContext &custom_context) {
    GNode src_node, dst_node;
    
    // 1. 查找节点
    if (!FindNodes(graph, src_node, dst_node)) {
        return GRAPH_SUCCESS;
    }
    
    // 2. 检查连接关系
    if (!CheckNodesHaveEdge(graph, src_node, dst_node)) {
        return GRAPH_SUCCESS;
    }
    
    // 3. 创建新节点
    GNode node_gemm;
    CreateGEMMNode(graph, src_node, node_gemm);
    
    // 4. 添加输入输出
    if (!AddInputsAndOutputs(graph, src_node, dst_node, node_gemm)) {
        custom_context.SetErrorMessage("Add inputs and outputs failed.");
        return -1;
    }
    
    // 5. 删除旧节点
    RemoveOldNodesEdgesAndAddGemmOutput(graph, src_node, dst_node, node_gemm);
    
    return GRAPH_SUCCESS;
}

REGISTER_CUSTOM_PASS("FuseMatMulAndAddPass")
    .CustomPassFn(FuseMatMulAndAddPass)
    .Stage(CustomPassStage::kBeforeInferShape);
```

## 四、使用自定义Pass

### 1. 编译动态库

将改图函数编译成仅以".so"结尾的动态库文件。

### 2. 部署动态库

将".so"文件复制到：
```
${INSTALL_DIR}/opp/vendors/*xxx*/custom_fusion_passes/
```

- `${INSTALL_DIR}`: CANN软件安装路径，默认为 `/usr/local/Ascend/cann`
- `*xxx*`: 有且仅有一层自定义目录
- `custom_fusion_passes`: 该目录下不能有子目录

### 3. 编译模型

支持以下入口编译模型：
- 使用ATC工具进行模型转换
- 编译Graph为离线模型
- 编译并运行Graph

## 五、结果验证

### 设置环境变量

设置 `DUMP_GE_GRAPH` 环境变量以dump图文件。

### 查看图文件

程序执行完毕后，会在当前路径生成 `ge_onnx*.pbtxt` 等图文件，使用Netron等可视化软件查看。

### 不同阶段的图文件

**在InferShape之前执行：**
- `ge_onnx_xxxx_PreRunBegin.pbtxt`: 融合前的图
- `ge_onnx_xxxx_RunCustomPassBeforeInfershape.pbtxt`: 融合后的图

**在InferShape之后执行：**
- `ge_onnx_xxxx_PrepareAfterInferFormatAndShape.pbtxt`: 融合前的图
- `ge_onnx_xxxx_RunCustomPass_AfterInferShape.pbtxt`: 融合后的图

**在内置融合Pass之后执行：**
- `ge_onnx_xxxx_OptimizeOriginalGraph_FeGraphFusionAfter.pbtxt`: 融合前的图
- `ge_onnx_xxxx_RunCustomPassAfterBuiltinFusionPass.pbtxt`: 融合后的图

## 六、注意事项

1. **返回值处理**: 改图接口需要判断返回值，建议使用 `custom_context.SetErrorMessage("xxx")` 方法设置错误信息
2. **自定义算子**: 如果需要替换为CANN不支持的算子，需要先通过Ascend C自定义该算子
3. **错误码**: 建议使用小于0的值作为返回的错误码，大于0的值可能会和框架已使用的错误码产生冲突
4. **可用接口**: 修改Graph时，只能使用以下接口：
   - CustomPassContext
   - Graph~GNode
   - PassReceiver
   - PassRegistrationData
   - REGISTER_CUSTOM_PASS
   - StreamPassContext

## 七、参考资源

- 官方文档: https://www.hiascend.com/document/detail/zh/canncommercial/850/graph/graphdevg/atlasag_25_0027.html
- 样例源码: https://gitee.com/ascend/samples/blob/master/cplusplus/level1_single_api/3_ir/2_fuse_matmul_add_pass/src/fuse_matmul_add_pass.cpp
- Ascend C算子开发指南: https://www.hiascend.com/document/detail/zh/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_map_10_0002.html