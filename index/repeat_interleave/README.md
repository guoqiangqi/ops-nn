# RepeatInterleave

本目录包含RepeatInterleave算子的完整实现，包括aclnn接口、算子定义、形状推导、AscendC内核实现及对应测试用例。

## 目录结构

| 目录/文件 | 说明 |
| --- | --- |
| `op_api/` | RepeatInterleave算子aclnn接口实现（含RepeatInterleave、RepeatInterleaveInt、RepeatInterleaveIntWithDim、RepeatInterleaveTensor、RepeatInterleaveWithDim五类接口） |
| `op_host/` | 算子定义、形状推导及tiling实现（`arch35/` 为ascend950/ascend350/ascend960dt/ascend960pr平台的tiling） |
| `op_kernel/` | AscendC内核实现（`arch35/` 下含标量、小形状、repeat、gather等多种内核模板） |
| `op_graph/` | 算子图模式原型定义 |
| `docs/` | 五类aclnn接口的中英文接口文档 |
| `examples/` | 五类接口的调用示例 |
| `tests/` | 算子单元测试（ut）与系统测试（st）用例 |

## 支持的产品型号

ascend950、ascend350、ascend960dt、ascend960pr。

如需在其他平台补充支持，请参考[贡献流程](../../CONTRIBUTING.md)。
