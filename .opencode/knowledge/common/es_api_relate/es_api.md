# ES API接口

## 类和结构体

### CompliantNodeBuilder
 - 功能描述：节点构建器类，用于构建符合IR规范的图节点，该类提供了链式API来定义节点的IR输入、输出、属性等信息，确保生成的节点符合IR规范要求，属于ES generated API内部调用的类，构图者如果直接基于ES generated API来构图，无需感知这个类，如果要自定义ES API，则需使用此类提供的能力来构建节点。
 - 头文件/库文件：#include "compliant_node_builder.h"

### EsCGraphBuilder
 - 功能描述：C风格的图构建器结构体，C、C++的内部实现类，C用户构图调用esb_funcs.h接口即可，C++用户调用EsGraphBuilder类的对外接口即可。
 - 头文件/库文件：#include <es_c_graph_builder.h>

### EsCTensorHolder
 - 功能描述：表示ES API的C风格的输出类型；C用户构图调用esb_funcs.h接口即可，C++用户调用EsTensorHolder的类的对外接口即可。
 - 头文件/库文件：#include <es_c_tensor_holder.h>

### EsGraphBuilder
 - 功能描述：图构建器类，用于C++用户构建计算图，该类提供了创建输入等图元素的方法， 以及设置私有属性、构建最终图、服务C++的ES generated API的内联函数内部调用C的ES generated API转换逻辑等功能。
 - 头文件/库文件：#include "es_graph_builder.h"

### EsTensorHolder
 - 功能描述：节点输出表达类，用于C++构图，封装了C的张量操作接口，该类提供了对节点输出的各种操作，包括设置dataype、format、shape等信息，以及设置私有属性，算术运算操作等能力。
 - 头文件/库文件：#include "es_tensor_holder.h"

### EsTensorLike
 - 功能描述：泛EsTensorHolder类型，支持将标量和向量数值转为EsTensorHolder对象，便于C++构图接口可以直接传递数值来构图。
 - 头文件/库文件：#include <es_tensor_like.h>

## 函数
需要#include <ge/es_funcs.h>

EsCreateGraphBuilder：创建一个图构建器实例。

EsDestroyGraphBuilder：释放图构建器资源。

EsCreateGraphInputWithDetails：创建一个图上的输入。

EsCreateGraphInput：创建一个图上的Data输入。

EsSetDataType：设置Tensor的数据类型，不设置默认为float。

EsSetFormat：设置Tensor的内存格式，不设置默认为ND。

EsSetShape：设置Tensor的shape，不设置默认为[]，也就是标量。

EsSetOriginSymbolShape：设置Tensor的shape的符号化表达，不设置默认无符号化信息。

EsCreateConstInt64：创建int64类型的Const节点。

EsCreateConstInt32：创建int32类型的Const节点。

EsCreateConstUInt64：创建uint64类型的Const节点。

EsCreateConstUInt32：创建uint32类型的Const节点。

EsCreateConstFloat：创建float类型的Const节点。

EsCreateVectorInt64：创建int64类型的向量常量。

EsCreateVectorInt32：创建int32类型的向量常量。

EsCreateVectorUInt64：创建uint64类型的向量常量。

EsCreateVectorUInt32：创建uint32类型的向量常量。

EsCreateVectorFloat：创建float类型的向量常量。

EsCreateScalarInt64：创建int64类型的标量常量。

EsCreateScalarInt32：创建int32类型的标量常量。

EsCreateScalarUInt64：创建uint64类型的标量常量。

EsCreateScalarUInt32：创建uint32类型的标量常量。

EsCreateScalarFloat：创建float类型的标量常量。

EsCreateVariable：创建变量节点。

EsSetGraphOutput：设置图的输出。

EsBuildGraphAndReset：本接口返回ge::Graph实例的指针，所有权转移给调用方。

EsGetOwnerBuilder：本接口返回EsCGraphBuilder实例的快照，所有权不发生转移。

EsGetProducer：本接口返回ge::GNode实例的快照。

EsAddControlEdge：控制边连接函数。

EsCreateEsCTensor：本接口用于C用户创建EsCTensor。

EsCreateEsCTensorFromFile：用于C用户通过binary文件创建EsCTensor。

EsSetInt64AttrForGraph：设置图的int64类型属性。

EsSetStringAttrForGraph：设置图的字符串类型属性。

EsSetBoolAttrForGraph：设置图的布尔类型属性。

EsSetInt64AttrForTensor：设置Tensor的int64类型属性。

EsSetStringAttrForTensor：设置Tensor的字符串类型属性。

EsSetBoolAttrForTensor：设置Tensor的布尔类型属性。

EsSetInt64AttrForNode：设置节点的int64类型属性。

EsSetStringAttrForNode：设置节点的字符串类型属性。

EsSetBoolAttrForNode：设置节点的布尔类型属性。