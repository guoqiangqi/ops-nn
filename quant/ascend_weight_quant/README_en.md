# AscendWeightQuant

English | [简体中文](./README.md)

If you want to contribute the AscendC implementation of this operator, refer to [contribution process](../../CONTRIBUTING_en.md).

## Description

Weight quantization operator in the quantization pipeline (opFile=Null graph-processing operator, no kernel implementation, handled at compile time by fusion passes).

- Inputs: `x` (int8, HWCN, required), `offset` (int8, HWCN, required)
- Output: `y` (int8, HWCN, required)
- Attribute: `dst_type` (optional int, defaults to `DT_INT8`)
- Supported SoCs: ascend950 / ascend960dt / ascend960pr
- aclnn: aclnn_exclude (not exposed as an aclnn interface)
