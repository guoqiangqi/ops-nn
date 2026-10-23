# ScaleNZ 输入约定

适用 Ascend 950 的 MXFP8/MXFP4，`group_sizes=[1,1,32]`；weight 可使用 ND 或已有的 WeightNZ 输入方式。公开 Torch、ACLNN 接口和转置参数均不变。

## 用户必须在 format cast 前整理 scale

设矩阵乘有效维度为 M/K/N，`Kg=ceil(K/64)`。ScaleB 在 `npu_format_cast` **之前和之后**的逻辑 shape 均须为 **`[batch_B..., Kg, N, 2]`**，与 weight 是否转置无关。物理 storage 为 `[batch_B..., ceil(N/16), Kg, 16, 2]`。

现有 E8M0 format cast 的源 tensor 支持三维 `[Kg,N,2]` 和四维 `[B,Kg,N,2]`；更高 rank 不属于这条现有转换通路的支持范围。

若原 scale 是 `[batch_B..., N, Kg, 2]`，先执行 `transpose(-3,-2).contiguous()` 再转换。必须真实交换轴及数据，不能用 `reshape` 代替。转换后直接传入 QBMM，不再转置 ScaleNZ。

若当前运行时不支持原生 E8M0 的连续化算子，可先在 CPU 或 uint8 数据上完成上述换轴，再按下文现有 dtype 参数转换。该步骤必须保留 E8M0 的原始字节值。

```python
# scale_kn: E8M0，逻辑 shape [batch_B..., Kg, N, 2]
scale_nz = torch_npu.npu_format_cast(scale_kn.contiguous(), 29)
out = torch_npu.npu_quant_matmul(
    a, weight, scale_nz, pertoken_scale=scale_a,
    output_dtype=torch.bfloat16, group_sizes=[1, 1, 32])
```

GE 中同一 uint8 图输入可以供多个 E8M0 MX 消费者使用；若还要按其他 dtype 消费同一数据，应提供独立图输入，避免重解释影响其他消费者。

GE 的 packed FP4 WeightNZ 字节输入也只能共享给兼容的 MX 权重消费者。外部非连续 FP4 ScaleA 转置视图若还供其他消费者使用，需要为该 matmul 提供独立输入，防止内部轴适配影响共享分支。

若使用 uint8 携带 E8M0 数据，沿用现有 dtype 参数，不增加任何参数：

```python
scale_nz = torch_npu.npu_format_cast(
    scale_kn_u8.contiguous(), 29,
    customize_dtype=torch_npu.float8_e8m0fnu,
    input_dtype=torch_npu.float8_e8m0fnu)
out = torch_npu.npu_quant_matmul(
    a, weight, scale_nz, pertoken_scale=scale_a_u8,
    scale_dtype=torch_npu.float8_e8m0fnu,
    pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
    output_dtype=torch.bfloat16, group_sizes=[1, 1, 32])
```

A/ScaleA 和 ND ScaleB 沿用原有 shape、转置及 batch 约束。不要把 ScaleNZ 的固定轴约定套用到 ND scale。FP4 矩阵的打包与偶数内轴约束也沿用原有接口要求。

MXFP4 + WeightNZ 继续遵守现有 `transposeX1=False` 限制；MXFP4 的 TF/TT 场景可使用 ND weight + ScaleNZ。

## ACLNN 直调

1. 将 ND E8M0 ScaleB 整理为 `[batch_B..., Kg, N, 2]`，构造对应逻辑 shape/连续 stride 的 `aclTensor`。
2. 调用原有 `aclnnNpuFormatCastCalculateSizeAndFormat(src, 29, ACL_FLOAT8_E8M0, ...)`，按返回结果分配 `[batch_B..., ceil(N/16), Kg, 16, 2]` storage。
3. 调用原有 `aclnnNpuFormatCastGetWorkspaceSize` 和 `aclnnNpuFormatCast`。传给 QBMM 的 ScaleB 描述符中，view shape 保留 `[batch_B..., Kg, N, 2]`，storage shape 使用实际 NZ shape，format 为 `ACL_FORMAT_FRACTAL_NZ`，dtype 为 `ACL_FLOAT8_E8M0`。view stride 为逻辑连续 stride，offset 为 0。
4. B 为 ND 时使用 `aclnnQuantMatmulV5GetWorkspaceSize` / `aclnnQuantMatmulV5`；B 为 NZ 时使用 `aclnnQuantMatmulWeightNzGetWorkspaceSize` / `aclnnQuantMatmulWeightNz`。两者参数不变。B 的 shape/stride 和 `transposeX2` 按原有规则填写，ScaleNZ 不随 `transposeX2` 换轴。

## 校验位置和边界

| 通路 | 校验 |
| --- | --- |
| Torch eager | op-plugin 保留 A/ScaleA、ND B/scale 转置检查；ScaleNZ 不比较 B/scale 的 stride 转置状态。随后进入 ACLNN。 |
| ACLNN 直调 / eager 下层 | `QuantMatmulChecker` 检查 ScaleNZ 的逻辑 shape、物理 storage、batch、dtype、group、offset 和连续 view。不会按 B 转置改写 ScaleNZ 的轴。 |
| Torch GE 图模式 | 使用真实输入 format 识别 ScaleNZ，接入已有 V3 MX 计算；下层 V3 host 检查 origin shape `[Kg,N,2]` 与 storage shape。动态维度在具体 shape 的编译/tiling 阶段检查。 |
| ACLGraph / npugraph_ex | 执行原 Torch 算子及 ACLNN 路径，首次 capture 时完成同样的输入检查。私有格式输入使用既有 `clone_input=False` 配置，见下文。 |

GE 路径须同步合入 TorchAir 适配及 GE 的 E8M0 NZ shape 推导修复，避免套用普通 NZ 的尾两轴转换规则。Torch eager/ACLNN 不依赖这项 GE 修复。

ACLGraph / npugraph_ex 的通用输入克隆在当前 950 运行时不能复制 NZ 私有格式。这是已有私有格式限制，使用原有配置 `config.debug.aclgraph.clone_input=False`；直接使用 `backend="npugraph_ex"` 时设置 `options={"clone_input": False}`。capture/replay 期间复用原输入 buffer，更新其内容时也应保持原来的格式和 shape。更换输入地址可能触发现有复制流程，本次不扩展通用私有格式复制能力。

这里的 shape 校验只验证维度约定，**不追溯用户之前的转置操作**。`N==Kg` 时，两轴填反仍可能具有相同 shape；错误数据顺序也不能由 shape 检查识别。用户必须在 format cast 前保证 K 分组轴、N 轴及数据含义正确。
