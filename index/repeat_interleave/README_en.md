# RepeatInterleave

English | [简体中文](./README.md)

This directory contains only the aclnn interface corresponding to the RepeatInterleave operator; if you want to contribute the AscendC implementation of this operator, refer to the [contribution process](../../CONTRIBUTING_en.md).

## Graph Operator Contract

The graph operator schema is defined in `op_graph/repeat_interleave_proto.h`. When `axis` is omitted, the default value `1000` flattens `x` before producing a one-dimensional output. The `repeats` tensor must contain either one element or `x.numel()` elements. With an explicit `axis`, `repeats` must contain either one element or the length of that axis.
