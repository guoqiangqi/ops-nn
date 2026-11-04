# AscendDequant

如您想要贡献该算子的AscendC实现，请参考[贡献流程](../../CONTRIBUTING.md)。

## 本仓移植说明

- OpDef 接口按 Ascend950 实际可执行组合收敛为 `x:int32, deq_scale:uint64 -> y:float16`，`x/y` 格式列为 `ND`（原骨架中的 NCHW/NHWC/NCDHW/NDHWC 组合不在本 kernel 支持范围内；通道轴仍按 rank 约定计算）。
- 属性 `dtype` 默认值统一为 `1`（float16），与 OpDef、proto 和 tiling 实现保持一致；`dtype=0` 在 InferShape/Tiling 阶段显式拒绝。
- `deq_scale` 低 32 位按 fp32 位模式解码，高 32 位忽略；tilingKey 按合轴前的有效 rank 分档（≤4 → 0，5–8 → 1）。
- 新增 `op_kernel/arch35` 实现、`op_host/arch35` tiling、`op_host/config/{ascend950,ascend960dt}` 二进制配置以及 op_host/op_kernel UT。
