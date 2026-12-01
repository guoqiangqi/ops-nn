# AscendWeightQuant

[English](./README_en.md) | 简体中文

如您想要贡献该算子的AscendC实现，请参考[贡献流程](../../CONTRIBUTING.md)。

## 功能说明

量化链路中的权重量化算子（opFile=Null，无 kernel 实现，仅由融合 pass 在图编译期处理）。

- 输入：`x`、`offset`（均为必选 INT8、HWCN Tensor），`offset` 的 shape 必须与 `x` 一致。
- 输出：`y` 的 shape 与 `x` 一致。GE IR 原型允许 `DT_INT8`/`DT_INT4`，由 `dst_type` 指定；当前 host `OpDef`/ops-info 注册只暴露 INT8 输出，`DT_INT4` 仅保留在 IR 层供融合流程使用。
- 属性：`dst_type`（可选 int，默认 `DT_INT8`；GE IR 层支持 `DT_INT8`/`DT_INT4`）
- host `OpDef`/ops-info 路径不支持动态 rank 或动态 shape。
- 支持芯片：ascend950 / ascend960dt / ascend960pr
- aclnn 侧：aclnn_exclude（不暴露 aclnn 接口）
