# BiasAdd-Conv 可行性实验

本目录保存新框架可行性调查使用的最小实验源码，目的是让调查结论在 CANNLab 环境重建后仍可复核。

## 隔离边界

- 本目录位于 `docs/` 下，不属于 `op_graph/fusion_pass` 或 `tests/ut/op_graph`；
- 当前 CMake 图插件只收集 `op_graph/*_graph*.cpp` 和 `op_graph/fusion_pass/*_pass.cpp`；
- 当前 UT CMake 只扫描 `tests/ut/op_graph`；
- 因此这里的 `.cpp` 和脚本不会被生产构建或正式 UT 自动收集；
- 编译产物只写入 `/tmp`，不得把实验类注册到生产插件。

## 已保存实验

| 目录 | 目的 | 状态 |
|---|---|---|
| `parent_const_probe/` | 验证父图 Const 映射 Data 的常量读取能力 | 已完成 |
| `conv_attr_probe/` | 观察当前实现的显式属性保持行为 | 已完成，证据边界见可行性报告第9.5节 |
| `conv_semantic_probe/` | 验证三种真实 Conv 的语义属性、完整描述和实际 Pattern 替换 | 已完成 |
| `f05_high_rank_bias_probe/` | 验证高维 Const bias 规范化和共享源保持 | 首轮已完成 |
| `f06_r_mode_multi_consumer_probe/` | 验证 R 模式多消费者和多输出边界映射 | 已完成 |

实验结果只证明对应框架能力或当前实现现象，不代替正式 UT，也不能改变冻结需求。
