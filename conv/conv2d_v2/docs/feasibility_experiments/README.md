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
| `f05_high_rank_bias_probe/` | 验证 InferShape 后恢复 `[C]` 描述和共享源保持的框架机制；不证明历史源图是 v2.5 融合正例 | 首轮已完成 |
| `f06_r_mode_multi_consumer_probe/` | 验证 R 模式多消费者和多输出边界映射 | 已完成 |
| `f08_control_edge_migration_probe/` | 验证边界外 StreamSwitch 到被替换 Tail 的控制依赖迁移 | 已完成，框架自动生成等价 NoOp 控制桥 |
| `f09_description_compatibility_probe/` | 验证 Conv output 与 Tail input 描述不完全一致时目标 Conv 仍可构造 | 已完成，`sourceValid=true, replacementValid=true` |
| `f10_r_shape_desc_probe/` | 验证 R 动态 shape 和 single/double Reshape 描述边界的目标图构造 | 已完成，动态 shape single/double 和 single 缺失 output 描述均可构造 |
| `f11_required_conv_inputs_probe/` | 验证缺少 Conv input0/input1 时 Pattern 匹配和目标 Conv 合法构图 | 已完成，缺任一必选输入时 Pattern 不进入 MeetRequirements；节点可分配但 InferShape 失败 |

实验结果只证明对应框架能力或实验时点的实现现象，不代替正式 UT，也不能改变冻结需求。特别是 F-05 的历史
`Conv2D + Add + [1,1,1,1,C]` 输入未证明只沿 Conv 通道轴广播，只能作为描述恢复机制证据。
