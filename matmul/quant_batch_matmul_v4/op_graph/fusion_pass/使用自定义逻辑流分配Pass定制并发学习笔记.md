# 使用自定义逻辑流分配Pass定制并发学习笔记

## 功能介绍

由于算子执行时间、核占用、带宽等执行时的因素影响，导致一套算法在不同硬件上并发效果不同，并且在编译阶段无法准确预估；目前并不存在一个完美的算法，在任意网络、任意硬件上都能达到最佳并发。

基于上述问题，引入该章节的特性，开放自定义逻辑流分配Pass的接入，用户可以结合图的拓扑结构、根据Profiling来分析具体网络在具体硬件上的硬件利用率，从而可以灵活地调整并发效果，一网一策，一卡一策，达到最优性能。

### 使用场景

使用自定义逻辑流分配Pass定制并发，一般有两种使用场景：

- 基于内置的逻辑流分配结果进行微调
- 基于图结构开发自研的流分配算法

### 相关概念

- **逻辑流**：与物理流对应的概念，在图上按某些条件（拓扑序、引擎归属）预分配的流，这条逻辑流上的任务将按先后顺序执行；本文讲述的流均为逻辑流。
- **流分配**：指定某几个任务可以并行执行，可以提升硬件利用率，降低模型执行时间。

### 基本流程

1. 调用`REGISTER_CUSTOM_PASS`注册宏，按照指定的Pass名称完成Pass的注册
2. 通过把函数编译成动态库插件方式，注册的Pass在逻辑流分配阶段之后被调用
3. 基于内置的流分配结果进行微调

### 示例代码框架

```cpp
#include "register_custom_pass.h"

// 用户自定义逻辑流分配函数
Status CustomStreamPassFunc(const ConstGraphPtr &graph, StreamPassContext &stream_context) {
    // 在此函数中定义逻辑流分配行为
    return GRAPH_SUCCESS;
}

// Pass注册，无需指定stage，默认在逻辑流分配阶段之后执行
REGISTER_CUSTOM_PASS("pass_name").CustomAllocateStreamPassFn(CustomStreamPassFunc);
```

### 关键组件说明

- **register_custom_pass.h**：存储在"CANN软件安装目录/cann/include/register/"目录下，包含该头文件，可使用Pass注册相关类，使用Pass注册相关接口。
- **Status**：成功返回ge::GRAPH_SUCCESS，返回其他全为失败。建议使用小于0的值作为返回的错误码，大于0的值可能会和框架已使用的错误码产生冲突。
- **CustomStreamPassFunc**：自定义Pass的执行函数
- **graph**：待分配逻辑流的图，类型为ConstGraphPtr
- **stream_context**：StreamPassContext类对象，提供流分配相关方法
- **REGISTER_CUSTOM_PASS**：注册自定义Pass，"pass_name"可任意命名
- **CustomAllocateStreamPassFn**：注册自定义的逻辑流分配Pass执行函数

### 注意事项

开启强制单流开关时（options参数说明中ge.enableSingleStream设置为true），自定义逻辑流分配Pass不会被执行。

## 开发示例

### 前提条件

结合图结构和Profiling分析优化点：

**原图示例**：
- 算子1和算子2之间无数据依赖和控制依赖（有并发条件）
- 但在逻辑流分配后，算子1和2被分配了同一个Stream ID，串行执行

**Profiling分析结果**：
- 可以看出有并发条件的算子1和2为串行执行
- 可以基于本节提供的功能，修改为并行执行

**重要说明**：
有并发条件的算子若使用相同的计算资源，且存在资源的抢占和等待，并不总是能够获得并发收益，需要根据Profiling详细分析。

### 开发步骤

#### 1. 包含头文件

```cpp
#include <iostream>
// 自定义Pass接口头文件
#include "register_custom_pass.h"
```

#### 2. 开发自定义Pass

对节点分配新的Stream ID的示例代码：

```cpp
#include <iostream>
#include "register_custom_pass.h"

// 自定义流分配Pass
graphStatus AllocateStreamPass(const ConstGraphPtr &graph, StreamPassContext &context) {
    // 遍历图中所有直接子节点（即不递归子图）
    for (const auto &node : graph->GetDirectNode()) {
        AscendString node_name;
        node.GetName(node_name); // 获取节点名称
        // 判断节点是否为指定的Abs_1节点
        if (std::string(node_name.GetString()) == "Abs_1/unary_ops_composition_0_SquareAbs_1/unary_ops_composition_1_Abs") {
            // 为该节点分配一个新的Stream ID                 
            context.SetStreamId(node, context.AllocateNextStreamId());
        }
    }
    return SUCCESS;
}

// 注册自定义Pass
REGISTER_CUSTOM_PASS("AllocateStreamPass").CustomAllocateStreamPassFn(AllocateStreamPass);
```

**重要说明**：
用户获取待分配逻辑流的图后，只能对当前图上的节点做改动，即只能使用`GetDirectNode`接口获取本图中的所有节点。

## 如何使用自定义Pass

### 前提条件

请参见《CANN 软件安装指南》安装CANN软件包。

### 程序编译

#### 1. 获取样例

参见样例使用指导，获取其中的CCMakeLists.txt编辑脚本，并按照Sample中的目录结构，将用户自定义逻辑流分配函数`AllocateStreamPass.cpp`文件放在src目录下。

#### 2. 修改CMakeLists.txt

根据实际情况修改CMakeLists.txt文件中的如下信息：

- **ASCEND_PATH**：指定CANN软件安装后文件存储路径，以root安装用户为例，/usr/local/Ascend/cann
- **target_include_directories**：需要包含的头文件，对于本示例，无需修改。如果是用户自行开发的代码，当需要添加头文件时，在示例下方直接增加行即可，注意不要删除原有项目。如果网络中有自定义算子，请增加自定义算子的原型定义头文件。
- **target_link_libraries**：需要链接的库，对于本示例，无需修改。如果是用户自行开发的代码，当需要添加链接库时，在示例下方直接增加行即可，注意不要删除原有项目。

#### 3. 执行编译命令

```bash
mkdir build && cd build
cmake .. && make
```

编译结束后，在build目录下生成动态库文件`lib*AllocateStreamPass*.so`。

#### 4. 部署动态库

将`lib*AllocateStreamPass*.so`拷贝到`${ASCEND_PATH}/opp/vendors/*xxx*/custom_fusion_passes/`目录下。其中"*xxx*"为用户自定义目录。（支持设置软链接的方式；".so"文件对可执行用户，需要有可读权限）

**加载规则**：
- 多个"${ASCEND_PATH}/opp/vendors/*xxx*"目录按照文本序排序后遍历寻找"custom_fusion_passes/"子目录
- 单个子目录内的".so"按照文本序加载，非".so"结尾的文件在加载时跳过
- *xxx*：有且仅有一层自定义目录
- custom_fusion_passes：该目录下不能有子目录

### 自定义Pass使用

支持但不限于如下几种入口编译模型文件：

如果要查看上述自定义Pass有没有生效，在编译模型前，需要dump图进行查看：在执行之前设置`DUMP_GE_GRAPH`环境变量，然后使用如下入口编译模型：

- 使用ATC工具进行模型转换
- 编译Graph为离线模型
- 编译并运行Graph

## 结果验证

### 动静混合模型特殊说明

若一个动态shape模型中有可下沉的部分，框架内部会将模型拆分为动态调度和下沉调度（静态子图）两部分，其中下沉调度可能有多个小模型；因此在对一个动静混合模型做自定义流分配时，自定义Pass前后的dump图将会有多份：第一份对应根图，后面若干份对应模型中的静态模型，当希望通过dump图查看分配结果时，最好通过查看build图之前最后一次自定义流分配的dump图。

### Dump图文件

设置了dump环境变量后，程序执行完毕，会在当前路径生成ge_onnx*.pbtxt等图文件，用户可以获取如下两张图，然后使用Netron等可视化软件查看：

- **ge_onnx_*xxx*_RunCustomPass_BeforeAssignLogicStream*.pbtxt**：Pass执行前的图
- **ge_onnx_*xxx*_RunCustomPass_AfterAssignLogicStream*.pbtxt**：Pass执行后的图

从Pass执行后的图中可以看出算子被分配了新的Stream ID。

### 效果验证

用户也可以基于模型编译完成的图，并结合Profiling，查看最终的效果：

1. 从编译完成的图中查看，算子前后产生了Send/Recv等流间同步算子
2. 执行生成Profiling，可知算子在两条流上并发执行

## 总结

自定义逻辑流分配Pass的主要价值：

1. **灵活性**：可以根据具体网络和硬件特性定制并发策略
2. **性能优化**：通过Profiling分析，一网一策，一卡一策，达到最优性能
3. **微调能力**：可以基于内置结果进行精细调整
4. **自研算法**：支持开发完全自定义的流分配算法

关键成功因素：
- 深入理解图的拓扑结构
- 结合Profiling数据分析硬件利用率
- 合理评估并发收益，避免资源竞争导致的性能下降