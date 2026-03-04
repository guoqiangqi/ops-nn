# Fixpipe Graph Fusion Module

## 概述

本模块从 canndev 仓迁移并适配 fixpipe 融合功能到 ops-nn 仓，提供图级别的算子融合优化能力。

## 功能说明

Fixpipe 是昇腾 AI 处理器（AI Core）上的硬件流水线融合优化机制，将多个连续算子融合为一个 FixPipe 算子，在硬件上作为一个完整的流水线执行，减少内存访问和调度开销。

### 融合模式

```
Cube + pre_conv + pre_act + (post_eltwise + post_act + post_quant) + post_transform
```

- **Cube**：核心计算算子（Conv2D、MatMul、Conv3D 等）
- **pre_conv**：卷积前处理（如 TransData）
- **pre_act**：前置激活函数
- **post_eltwise**：后置逐元素操作
- **post_act**：后置激活函数
- **post_quant**：后置量化操作
- **post_transform**：后置格式转换

## 迁移说明

本模块从 FE 框架迁移到 GE 新框架，主要改造包括：

1. **命名空间**：从 `fe::` 改为 `ge::fixpipe::`
2. **类型替换**：
   - `ge::NodePtr` → `ge::GNode`
   - `ge::ComputeGraph` → `ge::Graph`
   - `fe::Status` → `ge::Status`
3. **平台适配**：使用 `PlatformAdapter` 替代 `PlatformUtils`
4. **日志机制**：使用 `OPS_LOG` 宏替代 `FE_LOG` 宏
5. **节点操作**：适配 GE 新框架的节点遍历和属性操作接口

## 公开接口

### 1. GetFixpipeNodeList

```cpp
ge::Status GetFixpipeNodeList(ge::GNode conv_node);
```

初始化并匹配 fixpipe 节点。

**参数**：
- `conv_node`: 输入的卷积节点

**返回值**：
- `ge::GRAPH_SUCCESS`: 成功
- `ge::GRAPH_FAILED`: 失败

**功能**：
- 初始化平台适配器
- 读取 fixpipe 配置
- 检查节点类型和属性
- 生成匹配的 pass 列表

### 2. SelectFixpipeNodeList

```cpp
ge::Status SelectFixpipeNodeList(bool firstround_cut = true);
```

选择和修改匹配的 pass。

**参数**：
- `firstround_cut`: 是否第一轮裁剪，默认为 true

**返回值**：
- `ge::GRAPH_SUCCESS`: 成功
- `ge::GRAPH_FAILED`: 失败

**功能**：
- 修改匹配的 pass
- 记录输出锚点映射
- 筛选最优的融合方案

### 3. CreateFixpipeNode

```cpp
ge::Status CreateFixpipeNode(const std::string &pass_name, 
                             ge::Graph &graph, 
                             std::vector<ge::GNode> &new_nodes);
```

创建融合节点。

**参数**：
- `pass_name`: Pass 名称
- `graph`: 计算图
- `new_nodes`: 输出的新节点列表

**返回值**：
- `ge::GRAPH_SUCCESS`: 成功
- `ge::GRAPH_FAILED`: 失败

**功能**：
- 初始化输入策略
- 执行融合实现
- 创建 fixpipe 节点
- 重连边关系

## 使用示例

```cpp
#include "ops_nn/common/graph_fusion/fixpipe/fixpipe_utils.h"

void MyFusionPass(ge::Graph &graph) {
    // 初始化平台适配器
    if (ge::fixpipe::PlatformAdapter::Instance().Initialize() != ge::GRAPH_SUCCESS) {
        OPS_LOG_E("MyPass", "Failed to initialize platform adapter");
        return;
    }
    
    // 创建 FixpipeUtils 实例
    ge::fixpipe::FixpipeUtils utils;
    
    // 1. 初始化并匹配节点
    auto conv_node = /* 获取卷积节点 */;
    if (utils.GetFixpipeNodeList(conv_node) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E("MyPass", "Failed to get fixpipe node list");
        return;
    }
    
    // 2. 选择匹配的 pass
    if (utils.SelectFixpipeNodeList(true) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E("MyPass", "Failed to select fixpipe node list");
        return;
    }
    
    // 3. 创建融合节点
    std::vector<ge::GNode> new_nodes;
    if (utils.CreateFixpipeNode("MyFixpipePass", graph, new_nodes) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E("MyPass", "Failed to create fixpipe node");
        return;
    }
    
    OPS_LOG_I("MyPass", "Fixpipe fusion completed successfully");
}
```

## 文件结构

```
ops-nn/common/graph_fusion/fixpipe/
├── fixpipe_utils.h              # 公开接口头文件
├── fixpipe_utils.cc             # 主实现文件
├── fixpipe_common.h             # 数据结构定义
├── fixpipe_common.cc            # 公共实现
├── fixpipe_addinputstrategy.h     # 输入策略类
├── fixpipe_platform_adapter.h     # 平台适配层
└── fixpipe_platform_adapter.cc    # 平台适配实现
```

## 依赖

- GE 外部头文件（`ge/inc/external`）
- Runtime platform 组件（`runtime/pkg_inc/platform`）
- ops-nn common 组件（`common/inc`）

## 注意事项

1. **平台初始化**：使用前需要调用 `PlatformAdapter::Instance().Initialize()`
2. **图类型**：GE 新框架使用 `ge::Graph` 而不是 `ge::ComputeGraph`
3. **节点类型**：GE 新框架使用 `ge::GNode` 而不是 `ge::NodePtr`
4. **属性操作**：直接在 GNode 上调用 `GetAttr()`/`SetAttr()`
5. **节点遍历**：使用 `GetInDataNodesAndPortIndexs()`/`GetOutDataNodesAndPortIndexs()` 遍历

## 编译

本模块作为 ops-nn 的一部分编译，需要在 ops-nn 根目录执行：

```bash
cd ops-nn
bash build.sh
```

## 许可证

Apache License 2.0

## 作者

CANN Open Source Community
