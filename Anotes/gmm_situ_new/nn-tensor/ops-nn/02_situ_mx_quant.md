# SituMxQuant（Situ 激活 + MX 动态量化融合）

> "Situ 激活 → 在位 MX 量化" 的算子级实现，即 `group_matmul_situ_quant` 中 "situ_quant" 段（激活+量化）的直接参考。aclnn 接口：`aclnnSituMxQuant`。

- 源码路径：`ops-nn/quant/situ_mx_quant/`
- 支持芯片：仅 **Ascend 950PR&950DT 系列**
- 重要文件：`docs/aclnnSituMxQuant.md`、`op_host/situ_mx_quant_infershape.cpp`、`op_host/op_api/aclnn_situ_mx_quant.cpp`

## 1. 计算流程

### Step 1 — Situ 激活

```
situ_a = β × tanh(gate / β) × sigmoid(gate)
当 linear_beta > 0 时：up = linear_beta × tanh(up / linear_beta)
situOut = situ_a × up
```

- `activate_left` 语义：true 时 gate 取 x 的**前半部分**、up 取**后半部分**；false 时反之。

### Step 2 — MX 量化（OCP 算法）

```
shared_exp = floor(log2(max(|situOut_i|))) - emax
y_scale = 2^shared_exp   （E8M0 格式）
y = cast_to_fp8(situOut / y_scale)
```

- scale 分组粒度：每 64 个 y 元素（MX_BLOCK_SIZE=32 × SCALE_ALIGN_NUM=2）共享一组 E8M0 scale，尾轴多拼一维 2（`aclnn_situ_mx_quant.cpp:35-38,149-152`；`situ_mx_quant_infershape.cpp:100-111`）。

## 2. 输入输出（shape 与 dtype）

| 参数 | 方向 | shape | dtype | 格式 |
| --- | --- | --- | --- | --- |
| x | 输入 | 任意 1-8 维，最后一维须为 2 的倍数 | FLOAT16 / BFLOAT16 | ND |
| beta | 输入（标量） | - | double，>0，默认 1.0 | - |
| linearBeta | 输入（标量） | - | double，≤0 时禁用，默认 0.0 | - |
| activateLeft | 输入（标量） | - | bool，默认 false | - |
| axis | 输入（标量） | - | int64，仅支持 -1 | - |
| dstType | 输入（标量） | - | int64，{35: FLOAT8_E5M2, 36: FLOAT8_E4M3FN}，默认 36 | - |
| roundModeOptional | 输入（标量） | - | char*，仅 "rint" | - |
| **yOut** | 输出 | `x.shape[:-1] + [H]`，其中 **H = x.shape[-1] / 2** | FLOAT8_E4M3FN / FLOAT8_E5M2（须与 dstType 匹配） | ND |
| **yScaleOut** | 输出 | `x.shape[:-1] + [ceil(H/64), 2]`，2-9 维 | FLOAT8_E8M0 | ND |

- shape 推导代码：y = x 尾维减半（infershape.cpp:93-96）；yScale = y 的 axis 维替换为 `CeilDiv(yDim, 64)` 再追加一维 2（infershape.cpp:102-111）。
- x/yOut/yScaleOut 均支持非连续 Tensor。

## 3. 属性表（图模式 IR）

| 属性 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| beta | FLOAT | 1.0 | Situ 激活 β，必须 >0 |
| linear_beta | FLOAT | 0.0 | ≤0 不启用 |
| activate_left | BOOL | false | gate 取前/后半部分 |
| axis | INT | -1 | 量化轴，仅 -1 |
| dst_type | INT | 36 | 36=FLOAT8_E4M3FN，35=FLOAT8_E5M2 |
| round_mode | STRING | "rint" | 仅 "rint" |

## 4. 约束

- x 仅 FLOAT16/BFLOAT16；yOut 须与 dstType 匹配；yScaleOut 必须 FLOAT8_E8M0。
- x 最后一维须为 2 的倍数；不支持空 Tensor；axis 仅 -1；beta 必须 >0；roundMode 必须 "rint"。
- 输入 x 不支持包含 ±inf 或 nan。
- 备注：IR 层 dst_type 白名单额外含 40(FLOAT4_E2M1)/41(FLOAT4_E1M2)，但 aclnn 接口层仅放行 {35, 36}，以 aclnn 文档为准。
- yScaleOut shape 约束：`H = x.shape[-1]/2；scaleNum = ceil(H/64)；yScaleOut.shape = x.shape[:-1] + [scaleNum, 2]`。
- 默认确定性计算。
