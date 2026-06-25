# es工具手册

## 概述

ES（Eager Style）是一套函数风格的构图API，其语法类似Torch Eager模式脚本，因此称为Eager Style； 特点是通过函数表达连边和传递IR（Intermediate Representation）信息，相比通过算子原型（即IR）构建Graph的方式，ES构图的方式可以使用更少的代码量来构图，提升构图易用性的同时兼顾了一定的防呆能力。

ES整体分为三个关键组件：

 - ES基础数据结构：提供EsGraphBuilder、EsTensorHolder等ES构图基础数据结构API，详情请参见ES接口。
 - ES Code Generator：读取算子原型，生成每个算子的构图API的可执行程序。
 - Generated ES 构图API：由ES Code Generator在构建时生成或者已包含在CANN软件包中，用户可直接使用的构图API。

ES系列构图API有如下特点：
 - 基于算子原型自动CodeGen得来。 
 - 支持多语言：支持C、C++、Python三种语言。
 - 从API、ABI、IR语义三个维度支持向前、向后兼容。

### 1. ES构图API与IR的映射关系

在三种语言中，ES构图API与IR的映射逻辑相同，每个IR映射为一个函数，函数名取自IR类型（C接口前面会有Es前缀）。函数参数依次对应算子的输入和属性，返回值对应输出。

例如，算子Foo IR原型定义如下：

```c++
REG_OP(Foo)
    .INPUT(x1)
    .INPUT(x2)
    .OUTPUT(y1)
    .ATTR(a1, Int, 10)
    .ATTR(a2, Int, 20)
    .OP_END_FACTORY_REG(Foo)
```

在上述IR原型定义中，算子类型为Foo，算子输入为x1和x2，输出为y1，属性为a1和a2（默认值分别为10和20）；在ES构图API中，其对应的函数原型为：

函数名：Foo（C++ / Python）或EsFoo（C）。
参数：共 4 个，依次为x1、x2、a1、a2。
返回值：输出y1。
根据上述原则，生成的ES构图API函数原型实例为：

C语言：
```c
EsCTensorHolder* EsFoo(EsCTensorHolder* x1, EsCTensorHolder* x2, int64_t a1,  int64_t a2);
```

C++语言：
```c++
namespace ge {
namespace es {
EsTensorHolder Foo(const EsTensorLike &x1, const EsTensorLike &x2, int64_t a1 = 10,  int64_t a2 = 20);
}
}
```
在C++语言中：
 - 使用TensorLike类型表达输入，以支持实参可以直接传递数值的情况，比如Foo(t0, float(1.0))。
 - 为表达IR原型中某些属性是可选的，在ES构图API函数原型中可以通过为其设置默认参数来标识。

### 2. 头文件/模块拆分策略

每个IR原型定义在ES中对应一个独立的头文件（C和C++）及一个对应的Python模块（.py文件），例如上述Foo IR原型定义对应生成的ES头文件为：

C语言：es_Foo_c.h
C++语言：es_Foo.h
Python语言：es_Foo.py

## 如何通过ES构建graph

使用ES构建Graph，整体流程分为如下四个步骤：
1. 创建图构建器: 初始化图构建器实例，用于提供构图所需的上下文、工作空间及构建相关方法。
2. 添加起始节点: 起始节点指无输入依赖的节点，通常包括图的输入（如Data节点）和权重常量（如Const节点）。
3. 添加中间节点: 中间节点为具有输入依赖的计算节点，通常由用户构图逻辑生成，并通过已有节点作为输入连接。
4. 设置图输出: 明确图的输出节点，作为计算结果的终点。

构图过程中，主要涉及两个对象， 以C++为例：
 - Graph：表示最终构建完成的计算图，是构图的目标产物。
 - EsGraphBuilder：构图辅助类，提供节点添加、连接、属性设置等方法，并记录构图过程的中间状态。EsGraphBuilder仅在构图阶段存在，用于承载中间构建信息，是APP构图时直接操作的对象。在构图完成后，其内部状态被封装为Graph实例返回，EsGraphBuilder本身及其相关资源被释放。

### 通过ES构建graph实例

以下是使用C、C++两种语言实现ES构图的实例，以构造一个“两个输入求和”计算图为例：

C语言：
```c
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
```

C++语言：
```c++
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
```