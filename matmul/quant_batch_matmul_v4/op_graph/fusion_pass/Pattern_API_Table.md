# Pattern 类接口文档

> 来源: [昇腾社区 - Pattern 数据结构和接口](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendgraphapi/atlasgeapi_07_0209.html)

## 简介

用于定义图结构匹配的模板。该模板接收一个 Graph，用 Graph 来描述待匹配的图结构。

## 头文件

```cpp
#include <ge/fusion/pattern.h>
```

## Public 成员函数

| 函数名 | 说明 |
|--------|------|
| `explicit Pattern(Graph &&pattern_graph)` | 构造函数，使用右值引用接收一个图对象，用于定义待匹配的图结构 |
| `const Graph &GetGraph() const` | 获取当前 Pattern 对象中保存的 Graph 图对象 |
| `Pattern &CaptureTensor(const NodeIo &node_output)` | 捕获图中特定节点的输出张量，将匹配到的节点输出添加到捕获列表中 |
| `Status GetCapturedTensors(std::vector<NodeIo> &node_outputs) const` | 获取所有在 Pattern 匹配过程中被捕获的张量列表 |
