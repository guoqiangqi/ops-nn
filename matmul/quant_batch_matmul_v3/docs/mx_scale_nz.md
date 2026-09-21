# QBMMV3 MXFP8 ScaleB NZ

参照 GroupedMatmul 的 MX ScaleB NZ 实现，支持权重 scale 预排布后直接从 GM 搬入 L1。ScaleND 调用保持原有行为，x1Scale 仍为 ND。

## 支持范围

- DAV3510，运行环境支持 Tensor API（asc-devkit >= 9.1.0）。
- x1/x2 为 FLOAT8_E4M3FN 或 FLOAT8_E5M2；x1 为 ND；x2 支持 WeightNZ（transposeX2=false），或 ND（transposeX1=false、transposeX2=true）。
- WeightNZ 模式的 transposeX1 沿用原有 MX 约束；新增 ND B 模式固定 false/true。
- x1Scale/x2Scale 为 FLOAT8_E8M0；groupSizeM/N/K=1/1/32。
- x2Scale 使用 FRACTAL_NZ，逻辑 view strides 连续且 view offset 为 0。
- 支持现有 MX batch/broadcast 规则；ScaleB 的 batch 维与对应权重一致。
- 不支持 MXFP4、ND B 的其他转置组合、WeightNZ 的 transposeX2=true、MC2 外部 tiling 或 CMCT 路径的 ScaleNZ 输入。这些组合会被拒绝。

## 布局

令 Kg=ceil(K/64)、N1=ceil(N/16)，x2Scale：

- view/origin shape：WeightNZ 非转置为 `[batch..., Kg, N, 2]`；ND B 转置为 `[batch..., N, Kg, 2]`。
- storage shape：`[batch..., N1, Kg, 16, 2]`。
- 每个 E8M0 元素占 1 字节；N 尾部补齐至 16，建议将 padding 填为 0x7f（1.0）。

将逻辑 ND 数据打包时：

```text
nz[batch, n/16, kg, n%16, pair] = nd[batch, kg, n, pair]
batchStride = ceil(N/16) * 16 * Kg * 2
offset = batch * batchStride + (((n/16 * Kg + kg) * 16 + n%16) * 2 + pair)
```

pair=0/1 对应同一 K64 区间的前/后 32 个 K 元素。此格式的 C0=2，不应使用普通 FP8 权重 NZ 的 C0=32 shape。

通过 `aclCreateTensor` 保留上述 view/storage shape，以 `aclnnQuantMatmulWeightNzGetWorkspaceSize` 的 x2Scale 参数传入。ND B 转置使用 `aclnnQuantMatmulV5GetWorkspaceSize`，显式 transposeX1=false、transposeX2=true。WeightNZ 和 ScaleNZ 各自持有独立缓冲区；权重转换不会自动生成 ScaleNZ。

## 实现

WeightNZ ACLNN 在预处理前校验私有 scale。V5 接受规范的转置 view，并在 CreateView 后恢复原 storage shape/format、更新 origin shape；跳过对 ScaleNZ 的 ND 连续化和 GetNDFormat，随后校验完整私有描述。Tiling 使用 origin shape 判断量化模式，另行校验完整 storage shape，并将 scaleFormat 纳入 tiling cache。算子注册和二进制配置包含 MXFP8/WeightNZ/ScaleNZ 与 MXFP8/ND/ScaleNZ 组合，编译期 FORMAT_SCALE 区分 ND/NZ，无需改变原 tiling key 编码。

Blaze 的普通 MX、无 batch、L0C ping-pong、StreamK 入口通过 `tuple<WeightLayout, nn_layout_ptn>` 传入 ScaleB GM layout；ops-tensor 复用 GroupedMatmul 的布局选择方式，并按 N16 padding 计算 batch stride。依赖 [ops-tensor PR #399](https://gitcode.com/cann/ops-tensor/merge_requests/399) 的 QBMM ScaleNZ 布局支持；CMCT 不接受该布局。

## 验证

新增 shape 单测覆盖 N/K 尾块、多 batch 维、错误 rank、错误 N1/Kg/N0/C0、转置 view、batch 不匹配和非正维度；另有 cache ND/NZ 区分及 Reset 测试。

本次同步了组合版 PR #10959 中的 ND B NT / ScaleNZ API、校验与注册适配，并补充形状回归测试。
这些功能文件与已完成设备验证的组合版一致；组合版的设备证据包括目标大 case、随机 A/B、K 尾块和旧 WeightNZ 路径。
本 ScaleNZ-only 分支保留原始性能选路及 N 分块行为，未合入 #10869/#398，尚未对该独立提交重新执行设备编译与性能测试。
不能将组合版 453.520 us 的结果当作本分支的性能结果。宿主 shape 的 42 组组合及注册一致性检查复用相同代码。
完整 kernel CPU UT 在当前 CANN 9.2 的 c_api/tikicpulib 头文件处存在编译兼容性问题。

## torch 静态图 NT 输入

B 为 ND `[N,K]`，ScaleB 的原始逻辑描述为 `[N,Kg,2]`，但其物理缓冲区按
`[N1,Kg,16,2]` 预打包。进入静态图前对 B 和 ScaleB 分别执行 `.transpose(0,1)`，
传入 `torch_npu.npu_quant_matmul`。V5 根据 B stride 恢复 transposeX2=true；
ScaleB 只恢复逻辑描述，不能使用普通 `contiguous()` 或普通权重 format_cast 重新排列。
使用 npugraph_ex 时设 `clone_input=False`，以保留私有 storage 描述。
