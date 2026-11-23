# RepeatInterleave

English | [简体中文](./README.md)

This directory contains the complete implementation of the RepeatInterleave operator, including aclnn interfaces, operator definition, shape inference, AscendC kernel implementations and corresponding test cases.

## Directory Structure

| Directory/File | Description |
| --- | --- |
| `op_api/` | aclnn interface implementations of the RepeatInterleave operator (five kinds of interfaces: RepeatInterleave, RepeatInterleaveInt, RepeatInterleaveIntWithDim, RepeatInterleaveTensor and RepeatInterleaveWithDim) |
| `op_host/` | Operator definition, shape inference and tiling implementation (`arch35/` is the tiling for ascend950/ascend350/ascend960dt/ascend960pr) |
| `op_kernel/` | AscendC kernel implementations (`arch35/` contains multiple kernel templates such as scalar, small-shape, repeat and gather) |
| `op_graph/` | Operator graph prototype definition |
| `docs/` | Interface documentation of the five aclnn interfaces, in both Chinese and English |
| `examples/` | Invocation examples of the five interfaces |
| `tests/` | Unit test (ut) and system test (st) cases of the operator |

## Supported Products

ascend950, ascend350, ascend960dt, ascend960pr.

To add support on other platforms, refer to the [contribution process](../../CONTRIBUTING_en.md).
