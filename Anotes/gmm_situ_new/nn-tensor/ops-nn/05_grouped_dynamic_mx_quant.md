# GroupedDynamicMxQuant（MX 分组动态量化）

> MoE group 场景配套的在线（situ）量化算子：按 groupIndex 分组，各组以 32 基本块粒度做 MX 动态量化（FP8/FP4 输出 + E8M0 scale）。是 "group + situ quant" 的算子级直接参考。aclnn 接口：`aclnnGroupedDynamicMxQuant`（V1，仅 FP8）/ `aclnnGroupedDynamicMxQuantV2`（加 FP4、scaleAlg、dstTypeMax）。

- 源码路径：`ops-nn/quant/grouped_dynamic_mx_quant/`
- 支持芯片：仅 **Ascend 950PR&950DT 系列**
- 重要文件：`docs/aclnnGroupedDynamicMxQuant.md`、`docs/aclnnGroupedDynamicMxQuantV2.md`、`op_host/grouped_dynamic_mx_quant_infershape.cpp`、`op_graph/grouped_dynamic_mx_quant_proto.h`

## 1. 计算流程

**groupIndex 语义**：量化分组的起始索引，1 维；值 ≥0、非递减、**最后一个数必须等于 x 第 0 维大小**（cumsum 边界，g 个元素把 x 第 0 维切成 g 个 group）。

```
x 先在第 0 维按 groupIndex 分组
  → 每个 group 内按 k = blocksize(=32) 个元素分块
  → 每块计算尺度 mxscale_pre
  → 块内元素除以尺度并按 round_mode 转到 dst_type
  → 得到 y（按原位置）与 mxscale（按 groupIndex 分组、组内首维 pad 为偶数）
```

### scaleAlg 算法

| scaleAlg | 适用 dstType | 尺度算法 |
| --- | --- | --- |
| 0（V1 唯一） | FP8 / FP4 | MX 标准：`shared_exp = floor(log2(max_i(|V_i|))) - emax`，`mxscale = 2^shared_exp`，`P_i = cast_to_dst_type(V_i/mxscale, round_mode)`；emax：E4M3FN=8，E5M2=15，E2M1=2，E1M2=0 |
| 1 | 仅 FP8 | 块缩放 `S = Amax(block)/Amax(DType)`，提取无偏指数并向上取整（防溢出）转 UE8M0，`d_i = DType(d_i × 1/S_ue8m0)`；尾块补 0 |
| 2 | 仅 FP4 | dstTypeMax=0.0/6.0/7.0(E2M1)/1.875(E1M2) 时 ceil/floor 混合；其他 dstTypeMax 时块缩放但 Amax(DType) 取 dstTypeMax |

## 2. 输入输出（shape 与 dtype）

| 参数 | 方向 | shape | dtype | 格式 |
| --- | --- | --- | --- | --- |
| x | 输入 | 2 维 `[m, n]`；支持空 Tensor、非连续 | FLOAT16 / BFLOAT16 | ND |
| groupIndex | 输入 | 1 维 `[g]`；值 ≥0、非递减、`groupIndex[g-1] == x.shape[0]`；支持非连续 | INT32 / INT64 | ND |
| roundMode | 标量 | - | char*；FP8 仅 "rint"，FP4 支持 "rint"/"round"/"floor" | - |
| dstType | 标量 | - | int64；V1 ∈ {35:E5M2, 36:E4M3FN}；V2 另有 {40:E2M1, 41:E1M2}；必须与 y 的 dtype 一致 | - |
| blocksize | 标量 | - | int64，仅支持 32 | - |
| scaleAlg（V2） | 标量 | - | int64 ∈ {0,1,2}；FP4 仅 0/2，FP8 仅 0/1 | - |
| dstTypeMax（V2） | 标量 | - | double；仅 FP4 可设：E2M1 取 0.0 或 [6.0,12.0]，E1M2 取 0.0 或 [1.75,3.5) | - |
| **y** | 输出 | 与 x 完全一致 `[m, n]`；FP8 支持非连续，FP4 不支持 | FLOAT8_E4M3FN / FLOAT8_E5M2（V1）；V2 另有 FLOAT4_E2M1 / FLOAT4_E1M2 | ND |
| **mxscale** | 输出 | **3 维 `[m/(blocksize*2) + g, n, 2]`**（即 dim0 = m/64 + g，整除；dim1 = n；dim2 = 2）；不支持非连续 | FLOAT8_E8M0 | ND |

- shape 代码：`y = x`（infershape.cpp:57）；`mxscale.dim0 = x.dim0/(blockSize*2) + groupIdxDim0`，固定 3 维、末维 2（infershape.cpp:98-107）。
- 示例：x=[8,1]、groupIndex=[2]（值 {4,8}）→ y=[8,1]、mxscale=[8/64+2, 1, 2] = **[2,1,2]**。

## 3. 属性表（图模式 IR）

| 属性 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| round_mode | String | "rint" | 舍入模式 |
| dst_type | Int | 35 | 目标类型枚举 35/36/40/41 |
| blocksize | Int | 32 | 仅支持 32 |
| scale_alg | Int | 0 | 0=MX 标准 / 1=MxFP8 ceil-rounding / 2=MxFP4 动态范围 |
| dst_type_max | Float | 0.0 | 仅 FP4 生效 |

## 4. 约束

- `rank(mxscale) = rank(x) + 1`；`rank(x) = 2`、`rank(groupIndex) = 1`。
- y 为 FLOAT4_E2M1/E1M2 时，x 尾轴长度必须为偶数。
- mxscale 不支持非连续；groupIndex 不支持空。
- blocksize 仅 32；非法属性值报 161002；roundMode 空指针报 161001。
- 默认确定性实现。
