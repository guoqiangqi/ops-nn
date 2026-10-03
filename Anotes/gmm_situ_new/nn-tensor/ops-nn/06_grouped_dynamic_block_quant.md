# GroupedDynamicBlockQuant（Block 分组动态量化）

> MoE group 场景配套的另一种在线量化算子：按 groupList（cumsum）在 M 轴分组，以 rowBlockSize×colBlockSize 矩形块粒度量化为 FP8/HiFP8，输出 FP32 线性 scale。aclnn 接口：`aclnnGroupedDynamicBlockQuant`（V1）/ `aclnnGroupedDynamicBlockQuantV2`（仅多 dstTypeMax）。

- 源码路径：`ops-nn/quant/grouped_dynamic_block_quant/`
- 支持芯片：仅 **Ascend 950PR&950DT 系列**
- 重要文件：`docs/aclnnGroupedDynamicBlockQuant.md`、`docs/aclnnGroupedDynamicBlockQuantV2.md`、`op_host/grouped_dynamic_block_quant_infershape.cpp`、`op_graph/grouped_dynamic_block_quant_proto.h`

## 1. 计算流程

**groupList 语义**：M 轴（-2 轴）上每个 group 的偏移（cumsum 模式，groupListType 当前仅 0）；值 ≥0、非递减、**最后一个数与 x 的 -2 轴大小相等**。

```
input_max = block_reduce_max(abs(input))            # rowBlockSize × colBlockSize 块内绝对值最大
scale     = min(input_max / (FP8_MAX / HiF8_MAX / DST_TYPE_MAX), 1/min_scale)
y         = cast_to_[HiF8/FP8](input / scale)
```

- 分母按 dstType 选择：FP8_MAX（E5M2/E4M3FN 类型最大值）、HiF8_MAX（HIFLOAT8）、或 DST_TYPE_MAX（V2 且 dstType=34 且 dstTypeMax>0）。
- 每组（group）的 scale 维度额外 +1 行/条，容纳组内不能被 rowBlockSize 整除的尾部（infershape.cpp:50-52）。

## 2. 输入输出（shape 与 dtype）

| 参数 | 方向 | shape | dtype | 格式 |
| --- | --- | --- | --- | --- |
| x | 输入 | 2-3 维 `[M, N]` 或 `[B, M, N]`；支持非连续 | FLOAT16 / BFLOAT16 | ND |
| groupList | 输入 | 1 维 `[g]`；值 ≥0、非递减、`groupList[g-1] == x.shape[-2]`；支持非连续 | INT32（仅此一种） | ND |
| minScale | 标量 | - | double，≥0 | - |
| roundModeOptional | 标量 | - | char*；FP8（35/36）仅 "rint"；HIFLOAT8（34）支持 "round"/"hybrid"；空指针默认 "rint" | - |
| dstType | 标量 | - | int64 ∈ {34:HIFLOAT8, 35:FLOAT8_E5M2, 36:FLOAT8_E4M3FN} | - |
| rowBlockSize | 标量 | - | int64 ∈ {1, 128, 256, 512}（M 轴量化粒度） | - |
| colBlockSize | 标量 | - | int64 ∈ {64, 128, 192, 256}（N 轴量化粒度） | - |
| groupListType | 标量 | - | int64，当前仅 0（cumsum） | - |
| dstTypeMax（V2） | 标量 | - | double ∈ [0.0, 32768.0]；仅 HIFLOAT8 生效；0.0=类型原始最大值 | - |
| **yOut** | 输出 | 与 x 完全一致；不支持非连续 | HIFLOAT8 / FLOAT8_E4M3FN / FLOAT8_E5M2（与 dstType 对应） | ND |
| **scaleOut** | 输出 | x 为 `[M,N]`：**`[M//rowBlockSize + g, ceil(N/colBlockSize)]`**；x 为 `[B,M,N]`：**`[B, M//rowBlockSize + g, ceil(N/colBlockSize)]`**；不支持非连续 | FLOAT32 | ND |

- 示例：x=[4,2]、groupList=[1]（值 {1}）、rowBlockSize=1、colBlockSize=128 → y=[4,2]、scaleOut=[4/1+1, ceil(2/128)] = **[5,1]**。

## 3. 属性表（图模式 IR）

| 属性 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| min_scale | Float | 0.0 | scale 下限，非负 |
| round_mode | String | "rint" | FP8→rint；HIFLOAT8→round/hybrid |
| dst_type | Int | 35 | 34/35/36 |
| row_block_size | Int | 1 | ∈ {1,128,256,512} |
| col_block_size | Int | 128 | ∈ {64,128,192,256} |
| group_list_type | Int | 0 | 仅 cumsum |
| dst_type_max | Float | 0.0 | 仅 HIFLOAT8 生效，[0, 32768] |

## 4. 约束

- x 只能 2 维或 3 维；yOut.shape == x.shape。
- 仅支持 yOut 与 scaleOut 同时为空 Tensor 的场景。
- x、groupList 支持非连续；yOut、scaleOut 不支持。
- groupList 仅 INT32（与 MX 版的 INT32/INT64 不同）。
- 与 GroupedDynamicMxQuant 的核心差异：线性 FP32 scale（vs 2 的幂 E8M0）、矩形块粒度可配（vs 固定 32）、仅 FP8/HiF8 输出（V2 MX 版支持 FP4）。
- 默认确定性实现。
