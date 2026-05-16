# aclnnAdaptiveMaxPool2D 场景枚举

## 约束关系清单

| ID | 约束描述 | 涉及参数 | 关键词 | 需要枚举 | @solves target |
|----|---------|---------|--------|---------|---------------|
| C1 | output的dtype必须与input的dtype一致 | input, output | 一致 | 否 | output.dtype |
| C2 | indices的dtype必须与indicesDtype参数指定的类型一致 | indicesDtype, indices | 一致 | 否 | indices.dtype |
| C3 | output的dimensions必须与input的dimensions一致 | input, output | 一致 | 否 | output.dimensions |
| C4 | indices的dimensions必须与output的dimensions一致 | output, indices | 一致 | 否 | indices.dimensions |
| C5 | output的shape由input的batch/channel维度和outputSize决定 | input, outputSize, output | 满足公式 | **是** | output.shape |
| C6 | indices的shape与output的shape一致 | output, indices | 一致 | 否 | indices.shape |
| C7 | input的shape由dimensions和中间因子_N,_C,_H_in,_W_in决定 | input, _N, _C, _H_in, _W_in | 满足公式 | **是** | input.shape |
| C8 | 输出大小场景: outputSize相对于input空间维度的大小关系 | input, outputSize | 满足公式 | **是** | outputSize.value |

## 子场景枚举

### C5: output的shape由input的batch/channel维度和outputSize决定

| 子场景 ID | 描述 | @solves 应生成的值示例 |
|----------|------|---------------------|
| C5-S1 | 3D input -> 3D output: (C, H_out, W_out) | input.shape=(3,8,8), outputSize=[4,4] -> output.shape=(3,4,4) |
| C5-S2 | 4D input -> 4D output: (N, C, H_out, W_out) | input.shape=(2,3,8,8), outputSize=[4,4] -> output.shape=(2,3,4,4) |

### C7: input的shape由dimensions和中间因子决定

| 子场景 ID | 描述 | @solves 应生成的值示例 |
|----------|------|---------------------|
| C7-S1 | 3D input: (C, H_in, W_in) | dimensions=3 -> shape=(C, H_in, W_in) |
| C7-S2 | 4D input: (N, C, H_in, W_in) | dimensions=4 -> shape=(N, C, H_in, W_in) |

### C8: 输出大小场景

| 子场景 ID | 描述 | @solves 应生成的值示例 |
|----------|------|---------------------|
| C8-S1 | 下采样: H_out < H_in, W_out < W_in | H_in=32, W_in=32, outputSize=[8, 8] |
| C8-S2 | 等大小: H_out = H_in, W_out = W_in | H_in=16, W_in=16, outputSize=[16, 16] |
| C8-S3 | 上采样: H_out > H_in, W_out > W_in | H_in=8, W_in=8, outputSize=[32, 32] |
| C8-S4 | 混合: H_out > H_in, W_out < W_in | H_in=16, W_in=32, outputSize=[32, 8] |
| C8-S5 | 混合: H_out < H_in, W_out > W_in | H_in=32, W_in=16, outputSize=[8, 32] |
| C8-S6 | 全局池化: outputSize=[1, 1] | H_in=32, W_in=32, outputSize=[1, 1] |
| C8-S7 | 恒等映射: outputSize=[H_in, W_in] | H_in=16, W_in=16, outputSize=[16, 16] (same as C8-S2) |
| C8-S8 | 最小输入: H_in=1, W_in=1, outputSize=[1, 1] | input spatial = (1,1), outputSize=[1,1] |

## 场景覆盖验证

（步骤 4 阶段A 执行后回填）

| 子场景 ID | 是否出现 | 出现次数 | 备注 |
|----------|---------|---------|------|
