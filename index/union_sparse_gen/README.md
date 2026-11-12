# UnionSparseGen

对同一请求内相邻query选择的逻辑KV块求升序去重并集，并生成三个INT32输出：
`unionSparseIdx[H,G,U]`、`unionSparseCount[H,G]`、`exactMask[H,G,U×128]`。
exactMask的第i位表示组内query i是否可见该KV token，避免并集扩大单行的可见集合。

当前支持`blockShape=[1,128]、unionSize=8、maskType=0/1（默认0）、layoutSparsePattern=4、
isInputIdxSorted=true、residualBlockMode=0`，默认值即此集合。其他属性组合明确拒绝。
输入有效前缀需非降序，允许重复，不自动补入未选块。

有cuQ按前缀定位；省略cuQ时两侧seqUsed必传，按B个等容量槽位定位。
实际长度优先seqUsed，max属性数值忽略，不能替代缺失的实际长度。
G=Σceil(effectiveQ/8)，Lmax=max(1,max ceil(effectiveKV/128))，U=min(8K,Lmax)。
低层G名为`totalqUnionNum / totalq_union_num`，不保留旧关键字别名。

|目录|内容|
|---|---|
|op_api / op_graph|ACLNN、L0及图原型|
|op_host / op_kernel|A2/A5 tiling及设备实现|
|torch_extension|公共Python、Fake及原生Torch桥接|
|examples|ACLNN调用示例|
|tests/ut、tests/test_*.py|CPU参考、参数校验及设备回归|
|tests/st/aclnnUnionSparseGen|ATK YAML、generator、executor、200项配置及全NPU拼接性能基线|

- [ACLNN接口](docs/aclnnUnionSparseGen.md)：正式参数、长度契约、错误码和C++示例。
- [Torch接口](docs/torchapi_union_sparse_gen.md)：公共/低层入口、Fake、迁移与调用。
- [完整设计](docs/design.md)：数据流、A2/A5算法选择、UB、写回及同步约束。
- [编译安装与模型接入](docs/model_integration_and_build.md)：隔离安装和本期可执行示例。
- [ST交付与复现](tests/st/aclnnUnionSparseGen/README.md)、[验证摘要](tests/st/aclnnUnionSparseGen/validation_report.md)。

原始Qwen Y4无序TopK和隐式尾部不属于当前集合，不能直接接入；下游attention须单独验收。
本算子不封装attention，不修改模型路由。A3没有实机验证结论。
