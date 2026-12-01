# AscendWeightQuant

English | [简体中文](./README.md)

If you want to contribute the AscendC implementation of this operator, refer to [contribution process](../../CONTRIBUTING_en.md).

## Description

Weight quantization operator in the quantization pipeline (opFile=Null, no kernel implementation, handled only by fusion passes at graph compilation time).

- Inputs: `x` and `offset` (required INT8 tensors in HWCN format); `offset` must have the same shape as `x`.
- Output: `y` has the same shape as `x`. The GE IR prototype allows `DT_INT8`/`DT_INT4`, selected by `dst_type`; the current host `OpDef`/ops-info registration exposes only an INT8 output, while `DT_INT4` is retained at the IR layer for fusion flows.
- Attribute: `dst_type` (optional int, defaults to `DT_INT8`; the GE IR layer supports `DT_INT8`/`DT_INT4`)
- The host `OpDef`/ops-info path does not support dynamic rank or dynamic shape.
- Supported SoCs: ascend950 / ascend960dt / ascend960pr
- aclnn: aclnn_exclude (not exposed as an aclnn interface)
