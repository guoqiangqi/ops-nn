# ScaleNZ 输入约定

适用 Ascend 950 的 MXFP8/MXFP4，`group_sizes=[1,1,32]`；weight 仅支持已有的 WeightNZ 输入方式。公开 Torch、ACLNN 接口和转置参数均不变。

ScaleNZ 的 A/B 类型仅支持 E4M3FN/E4M3FN 和 E2M1/E2M1；输出支持 FP16、BF16、FP32。
包含 E5M2 的组合不在 WeightNZ 支持范围内，会返回参数错误。此限制不改变原有 ND scale 的类型支持。

## 用户必须在 format cast 前整理 scale

设矩阵乘有效维度为 M/K/N，`Kg=ceil(K/64)`。ScaleB 在 `npu_format_cast` **之前和之后**的逻辑 shape 均须为 **`[batch_B..., Kg, N, 2]`**，与 weight 是否转置无关。物理 storage 为 `[batch_B..., ceil(N/16), Kg, 16, 2]`。

现有 E8M0 format cast 的源 tensor 支持三维 `[Kg,N,2]` 和四维 `[B,Kg,N,2]`；更高 rank 不属于这条现有转换通路的支持范围。

若原 scale 是 `[batch_B..., N, Kg, 2]`，先执行 `transpose(-3,-2).contiguous()` 再转换。必须真实交换轴及数据，不能用 `reshape` 代替。转换后直接传入 QBMM，不再转置 ScaleNZ。

若当前运行时不支持原生 E8M0 的连续化算子，可先在 CPU 或 uint8 数据上完成上述换轴，再按下文现有 dtype 参数转换。该步骤必须保留 E8M0 的原始字节值。

```python
# scale_kn: E8M0，逻辑 shape [batch_B..., Kg, N, 2]
scale_nz = torch_npu.npu_format_cast(scale_kn.contiguous(), 29)
out = torch_npu.npu_quant_matmul(
    a, weight_nz, scale_nz, pertoken_scale=scale_a,
    output_dtype=torch.bfloat16, group_sizes=[1, 1, 32])
```


GE 的 packed FP4 WeightNZ 字节输入也只能共享给兼容的 MX 权重消费者。外部非连续 FP4 ScaleA 转置视图若还供其他消费者使用，需要为该 matmul 提供独立输入，防止内部轴适配影响共享分支。

若使用 uint8 携带 E8M0 数据，沿用现有 dtype 参数，不增加任何参数：

```python
scale_nz = torch_npu.npu_format_cast(
    scale_kn_u8.contiguous(), 29,
    customize_dtype=torch_npu.float8_e8m0fnu,
    input_dtype=torch_npu.float8_e8m0fnu)
out = torch_npu.npu_quant_matmul(
    a, weight_nz, scale_nz, pertoken_scale=scale_a_u8,
    scale_dtype=torch_npu.float8_e8m0fnu,
    pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
    output_dtype=torch.bfloat16, group_sizes=[1, 1, 32])
```

A/ScaleA 和 ND ScaleB 沿用原有 shape、转置及 batch 约束。不要把 ScaleNZ 的固定轴约定套用到 ND scale。FP4 矩阵的打包与偶数内轴约束也沿用原有接口要求。

MXFP4 + WeightNZ 继续保留 `transposeX1=False` 限制；本轮不支持 MXFP4 的 TF/TT ScaleNZ。

## ACLNN 直调

1. 将 ND E8M0 ScaleB 整理为 `[batch_B..., Kg, N, 2]`，构造对应逻辑 shape/连续 stride 的 `aclTensor`。
2. 调用原有 `aclnnNpuFormatCastCalculateSizeAndFormat(src, 29, ACL_FLOAT8_E8M0, ...)`，按返回结果分配 `[batch_B..., ceil(N/16), Kg, 16, 2]` storage。
3. 调用原有 `aclnnNpuFormatCastGetWorkspaceSize` 和 `aclnnNpuFormatCast`。传给 QBMM 的 ScaleB 描述符中，view shape 保留 `[batch_B..., Kg, N, 2]`，storage shape 使用实际 NZ shape，format 为 `ACL_FORMAT_FRACTAL_NZ`，dtype 为 `ACL_FLOAT8_E8M0`。view stride 为逻辑连续 stride，offset 为 0。
4. B 必须为 WeightNZ，使用 `aclnnQuantMatmulWeightNzGetWorkspaceSize` / `aclnnQuantMatmulWeightNz`。两者参数不变。B 的 shape/stride 和 `transposeX2` 按原有规则填写，ScaleNZ 不随 `transposeX2` 换轴。

## 支持通路与校验

| 通路 | 校验 |
| --- | --- |
| Torch 直调 | op-plugin 拒绝 ND B + ScaleNZ；保留 A/ScaleA 及 ND scale 的转置检查。WeightNZ + ScaleNZ 不比较 B/scale 转置状态，交给 ACLNN 检查固定 shape。 |
| ACLNN 直调 | 使用 WeightNz 接口；检查 WeightNZ 存储、dtype、转置限制，随后 `QuantMatmulChecker` 检查 ScaleNZ 的逻辑 shape、物理 storage、batch、dtype、group、offset=0 和连续 view stride。tiling 再检查 WeightNZ 及 ScaleNZ shape。V5 明确拒绝 ScaleNZ。 |
| ACLNN Graph | 使用同一 WeightNz GetWorkspaceSize 完成上述校验、分配 workspace；通过 `aclmdlRICaptureBegin` 捕获 WeightNz 执行，`aclmdlRICaptureEnd` 后执行 `aclmdlRIExecuteAsync` 回放。回放不重新运行 host 校验；输入 shape、format、stride 和地址须保持捕获约定，改变描述或地址需重新校验及捕获。 |
| Torch 图模式 | 本轮不支持，包括 TorchAir GE、torch.compile 的 ACLGraph / npugraph_ex；没有为这些路径保留新增适配。不影响原有 ND scale 场景。 |

ACLNN Graph 的 format cast、输入准备、GetWorkspaceSize 与 workspace 分配放在 capture 之前；输入、输出和 workspace buffer 保持有效，回放完成后再销毁模型。测试通过 ACL runtime 的原生 capture/replay API 验证，不依赖 TorchAir 图编译。

这里的 shape 校验只保证维度约定，**不追踪用户之前的转置操作**。`N==Kg` 时，轴含义相反仍可能具有相同 shape，错误数据顺序也无法由 shape 检查识别。用户必须在 format cast 前保证 K 分组轴、N 轴及数据含义正确。
