# MatchResult 函数接口表

| 序号 | 函数名 | 作用 |
|:---:|:---|:---|
| 1 | `MatchResult()` | 默认构造函数，构造空的MatchResult对象 |
| 2 | `explicit MatchResult(const Pattern *pattern)` | 带Pattern参数的构造函数，根据指定的模式构造MatchResult |
| 3 | `MatchResult(const MatchResult &other) noexcept` | 拷贝构造函数，深拷贝另一个MatchResult对象 |
| 4 | `MatchResult(MoveResult &&other) noexcept` | 移动构造函数，使用右值引用移动构造MatchResult |
| 5 | `MatchResult &operator=(const MatchResult &other) noexcept` | 拷贝赋值运算符，深拷贝赋值 |
| 6 | `MatchResult &operator=(MatchResult &&other) noexcept` | 移动赋值运算符，右值引用移动赋值 |
| 7 | `Status AppendNodeMatchPair(const NodeIo &pattern_node_out, const NodeIo &matched_node_out)` | 添加模式节点与实际匹配节点的映射关系，将pattern中的节点与图中匹配的节点关联起来 |
| 8 | `Status GetMatchedNode(const GNode &pattern_node, GNode &matched_node) const` | 根据模式中的节点获取图中实际匹配的节点，输入模式节点，输出匹配到的节点 |
| 9 | `std::vector<GNode> GetMatchedNodes() const` | 获取所有匹配的节点，返回包含所有匹配GNode的向量 |
| 10 | `Status GetCapturedTensor(size_t capture_idx, NodeIo &node_output) const` | 获取捕获的张量，根据捕获索引获取对应捕获的张量节点 |
| 11 | `std::unique_ptr<SubgraphBoundary> ToSubgraphBoundary() const` | 将MatchResult转换为子图边界对象，用于生成子图 |
| 12 | `AscendString ToAscendString() const` | 将MatchResult转换为AscendString字符串，便于日志输出和调试 |

## 补充说明

- **Pattern**: 匹配模式，通过PatternMatcher定义
- **GNode**: 图中的节点对象
- **NodeIo**: 节点的输入/输出接口
- **SubgraphBoundary**: 子图边界，用于定义子图的输入输出
- **AscendString**: 华为Ascend框架的字符串类型