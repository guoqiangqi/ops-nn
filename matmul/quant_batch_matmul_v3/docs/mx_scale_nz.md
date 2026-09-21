# QBMMV3 MXFP8 ScaleB NZ

参照 GroupedMatmul 的 MX ScaleB NZ 实现，支持权重 scale 预排布后直接从 GM 搬入 L1。ScaleND 调用保持原有行为，x1Scale 仍为 ND。

## 支持范围

- DAV3510，运行环境支持 Tensor API（asc-devkit >= 9.1.0）。
- x1/x2 为 FLOAT8_E4M3FN 或 FLOAT8_E5M2；x1 为 ND，x2 为 WeightNZ。
- transposeX2=false；transposeX1 沿用原有 MX 约束。
- x1Scale/x2Scale 为 FLOAT8_E8M0；groupSizeM/N/K=1/1/32。
- x2Scale 使用 FRACTAL_NZ，逻辑 view strides 连续且 view offset 为 0。
- 支持现有 MX batch/broadcast 规则；ScaleB 的 batch 维与对应权重一致。
- 不支持 MXFP4、x2 ND、transposeX2=true、MC2 外部 tiling 或 CMCT 路径的 ScaleNZ 输入。这些组合会被拒绝。

## 布局

令 Kg=ceil(K/64)、N1=ceil(N/16)，x2Scale：

- view shape：`[batch..., Kg, N, 2]`。
- storage shape：`[batch..., N1, Kg, 16, 2]`。
- 每个 E8M0 元素占 1 字节；N 尾部补齐至 16，建议将 padding 填为 0x7f（1.0）。

将逻辑 ND 数据打包时：

```text
nz[batch, n/16, kg, n%16, pair] = nd[batch, kg, n, pair]
batchStride = ceil(N/16) * 16 * Kg * 2
offset = batch * batchStride + (((n/16 * Kg + kg) * 16 + n%16) * 2 + pair)
```

pair=0/1 对应同一 K64 区间的前/后 32 个 K 元素。此格式的 C0=2，不应使用普通 FP8 权重 NZ 的 C0=32 shape。

通过 `aclCreateTensor` 保留上述 view/storage shape，以 `aclnnQuantMatmulWeightNzGetWorkspaceSize` 的 x2Scale 参数传入。V5 入口不接受 ScaleNZ。WeightNZ 和 ScaleNZ 各自持有独立缓冲区；权重转换不会自动生成 ScaleNZ。

## 实现

ACLNN 在预处理前校验私有 scale，跳过对它的 ND 连续化处理。Tiling 使用 origin shape 判断量化模式，另行校验完整 storage shape，并将 scaleFormat 纳入 tiling cache。算子注册已有对应的 MXFP8/WeightNZ/ScaleNZ 组合，编译期 FORMAT_SCALE 区分 ND/NZ，无需改变原 tiling key 编码。

Blaze 的普通 MX、无 batch、L0C ping-pong、StreamK 入口通过 `tuple<WeightLayout, nn_layout_ptn>` 传入 ScaleB GM layout；ops-tensor 复用 GroupedMatmul 的布局选择方式，并按 N16 padding 计算 batch stride。依赖 [ops-tensor PR #404](https://gitcode.com/cann/ops-tensor/merge_requests/404) 的 QBMM ScaleNZ 与每轮 KL1 的 L0C N 分块优化；CMCT 不接受该布局。

## 验证

新增 shape 单测覆盖 N/K 尾块、多 batch 维、错误 rank、错误 N1/Kg/N0/C0、转置 view、batch 不匹配和非正维度；另有 cache ND/NZ 区分及 Reset 测试。

本地仅完成宿主 C++ shape 测试和静态检查。完整 host UT、Blaze kernel 编译、设备精度及性能仍需在 CANN/Ascend 环境验证，尤其应覆盖非均匀 scale、N 非 16 对齐、K 非 64 对齐、batch 广播及所有调度路径。
