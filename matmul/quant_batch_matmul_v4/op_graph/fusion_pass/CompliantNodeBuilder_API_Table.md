# CompliantNodeBuilder 函数接口表

> 来源: [昇腾社区 - CompliantNodeBuilder ES接口](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendgraphapi/atlasgeapi_07_0406.html)

## 简介

节点构建器类，用于构建符合IR规范的图节点。该类提供链式API来定义节点的IR输入、输出、属性等信息，确保生成的节点符合IR规范要求。属于ES generated API内部调用的类。

## 头文件

```cpp
#include "compliant_node_builder.h"
```

## Public 成员函数

| 序号 | 函数名 | 作用 |
|:---:|:---|:---|
| 1 | `explicit CompliantNodeBuilder(ge::Graph *graph)` | 构造函数，传入图指针初始化构建器 |
| 2 | `~CompliantNodeBuilder()` | 析构函数 |
| 3 | `CompliantNodeBuilder(CompliantNodeBuilder &&) noexcept` | 移动构造函数 |
| 4 | `CompliantNodeBuilder(const CompliantNodeBuilder &)` | 拷贝构造函数 |
| 5 | `CompliantNodeBuilder &OpType(const char_t *type)` | 设置算子类型 |
| 6 | `CompliantNodeBuilder &IrDefInputs(std::vector<IrInputDef> input_ir_def)` | 定义IR输入 |
| 7 | `CompliantNodeBuilder &IrDefOutputs(std::vector<IrOutputDef> output_ir_def)` | 定义IR输出 |
| 8 | `CompliantNodeBuilder &IrDefAttrs(std::vector<IrAttrDef> attr_ir_def)` | 定义IR属性 |
| 9 | `CompliantNodeBuilder &Name(const char_t *name)` | 设置节点名称 |
| 10 | `CompliantNodeBuilder &InstanceDynamicInputNum(const char_t *ir_name, int32_t num)` | 设置实例动态输入数量 |
| 11 | `CompliantNodeBuilder &InstanceDynamicOutputNum(const char_t *ir_name, int32_t num)` | 设置实例动态输出数量 |
| 12 | `CompliantNodeBuilder &InstanceOutputDataType(const char_t *name, ge::DataType data_type)` | 设置输出数据类型 |
| 13 | `CompliantNodeBuilder &InstanceOutputShape(const char_t *name, const std::vector<int64_t> &shape)` | 设置输出形状 |
| 14 | `CompliantNodeBuilder &InstanceOutputOriginShape(const char_t *name, const std::vector<int64_t> &shape)` | 设置原始输出形状 |
| 15 | `CompliantNodeBuilder &InstanceOutputStorageShape(const char_t *name, const std::vector<int64_t> &shape)` | 设置存储输出形状 |
| 16 | `CompliantNodeBuilder &InstanceOutputFormat(const char_t *name, ge::Format format)` | 设置输出格式 |
| 17 | `CompliantNodeBuilder &InstanceOutputOriginFormat(const char_t *name, ge::Format format)` | 设置原始输出格式 |
| 18 | `CompliantNodeBuilder &InstanceOutputStorageFormat(const char_t *name, ge::Format format)` | 设置存储输出格式 |
| 19 | `ge::GNode Build() const` | 构建并返回图节点 |

## 对外函数

| 序号 | 函数名 | 作用 |
|:---:|:---|:---|
| 1 | `AttrValue CreateFrom(T &&t)` | 从给定值创建AttrValue属性值 |
| 2 | `bool ValuesEqual(const T &a, const T &b)` | 比较两个值是否相等 |
| 3 | `bool ValuesEqual(const std::vector<T> &a, const std::vector<T> &b)` | 比较两个向量是否相等 |
| 4 | `AttrValue CreateFromIfNotEqual(T &&value, typename std::decay<T>::type default_value)` | 如果值不等于默认值则创建AttrValue |
| 5 | `graphStatus AddEdgeAndUpdatePeerDesc(Graph &graph, GNode &src_node, int32_t src_port_index, GNode &dst_node, int32_t dst_port_index)` | 添加边并更新对端描述符 |

## 枚举类型

| 序号 | 枚举名 | 作用 |
|:---:|:---|:---|
| 1 | `IrAttrType` | IR属性类型枚举 |
| 2 | `IrInputType` | IR输入类型枚举 |
| 3 | `IrOutputType` | IR输出类型枚举 |

## 结构体

| 序号 | 结构体名 | 作用 |
|:---:|:---|:---|
| 1 | `IrAttrDef` | IR属性定义结构体 |
| 2 | `IrInputDef` | IR输入定义结构体 |
| 3 | `IrOutputDef` | IR输出定义结构体 |

## 内部类

| 序号 | 类名 | 作用 |
|:---:|:---|:---|
| 1 | `AnyTypeOperator` | 任意类型操作符类 |

## 补充说明

- **GNode**: 图中的节点对象
- **AttrValue**: 属性值类型
- **DataType/Format**: 数据类型和格式枚举
- **IrDefInputs/Outputs/Attrs**: IR定义接口，用于描述节点的IR规范
- 该类主要用于ES generated API内部实现，自定义ES API时需使用此类构建节点
