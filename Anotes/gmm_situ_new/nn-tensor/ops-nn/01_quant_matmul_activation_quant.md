# QuantMatmulActivationQuant（融合量化矩阵乘 + gelu 激活 + MX 动态量化输出）

> ops-nn 中与 `group_matmul_situ_quant` 的 "matmul → 激活 → 在位量化输出（y + yScale）" 三段融合结构完全一致的算子（普通 matmul，非 grouped）。双接口：x2 为 ND 格式走 `aclnnQuantMatmulActivationQuant`，x2 为 FRACTAL_NZ 格式走 `aclnnQuantMatmulActivationQuantWeightNz`。

- 源码路径：`ops-nn/matmul/quant_matmul_activation_quant/`
- 支持芯片：仅 **Ascend 950PR / Ascend 950DT**（host 注册 ascend950/ascend350）

## 1. 计算流程（三步）

### Step 1：MX matmul（含 scale 乘法与 bias）

```
matmulOut[m,n] = Σ_{j=0}^{kLoops-1} ( (Σ_{k=0}^{gsK-1} (x1Slice * x2Slice)) * (x1Scale[m/gsM, j] * x2Scale[j, n/gsN]) ) + bias[n]
```

- gsM/gsN/gsK = groupSizeM/N/K，当前仅支持 `[1, 1, 32]`。
- K 轴按 gsK 切片，`kLoops = ceil(K/gsK)`，尾片允许不足 gsK。
- scale tensor 实际 shape 中 K 方向分组为 **64**（2 个 32 块的 E8M0 交织为最后一维的 2）。

### Step 2：gelu 激活

- `gelu_tanh`：`activationOut = 0.5 * matmulOut * (1 + tanh(sqrt(2/pi) * (matmulOut + 0.044715 * matmulOut^3)))`
- `gelu_erf`：`activationOut = 0.5 * matmulOut * (1 + erf(matmulOut / sqrt(2)))`

### Step 3：MX 动态量化输出（尾轴按 32 分组）

| scaleAlg | 适用 | 算法 |
| --- | --- | --- |
| 0 | FP4/FP8 | OCP：`shared_exp = floor(log2(max_i|V_i|)) - emax`，`mxscale = 2^shared_exp`，`P_i = cast(V_i/mxscale)`；emax：E2M1=2，E4M3FN=8，E5M2=15 |
| 1 | 仅 FP8 | 块缩放 `S = Amax(block)/Amax(DType)`，指数向上取整转 UE8M0，`d_i = DType(d_i / S_ue8m0)`；尾块不足 32 补 0 |
| 2 | 仅 FP4_E2M1 | dstTypeMax=0/6/7 时 ceil/floor 混合；其他 dstTypeMax（6.0-12.0）时块缩放但 Amax(DType) 取 dstTypeMax |

- yScaleOut 对每两行数据做交织处理，尾轴分组数做偶数 pad（填 0）。

## 2. 输入输出（shape 与 dtype，ND 版）

记号：`m/k/n` 为逻辑矩阵乘维度；`batch` 为前 0~4 维（可不存在）。

| 参数 | 方向 | shape | dtype | 格式 |
| --- | --- | --- | --- | --- |
| x1 | 输入 | transposeX1=false：`(batch, m, k)`；true：`(batch, k, m)`；2-6 维 | FLOAT8_E4M3FN / FLOAT8_E5M2 / FLOAT4_E2M1 | ND |
| x2 | 输入 | transposeX2=false：`(batch, k, n)`；true：`(batch, n, k)`；2-6 维 | 同 x1 可选组合 | ND |
| x1ScaleOptional | 可选输入 | 3 维（不含 batch）：false：`(m, ceil(k/64), 2)`；true：`(ceil(k/64), m, 2)`；含 batch 3-7 维 | FLOAT8_E8M0 | ND |
| x2Scale | 输入 | false：`(ceil(k/64), n, 2)`；true：`(n, ceil(k/64), 2)` | FLOAT8_E8M0 | ND |
| biasOptional | 可选输入 | 1 维 `(n,)` 或 3 维 `(batch, 1, n)` | FLOAT32 | ND |
| **yOut** | 输出 | `(batch, m, n)`，2-6 维；batch 在 x1/x2 间右对齐广播 | FLOAT8_E4M3FN / FLOAT8_E5M2 / FLOAT4_E2M1（**由 x1 决定，须与 x1 一致**） | ND |
| **yScaleOut** | 输出 | `(batch, m, ceil(n/64), 2)`，3-7 维（语义：尾轴按 32 分组得 ceil(n/32) 后偶数 pad） | FLOAT8_E8M0 | ND |

UT 验证：m=128, k=512, n=256 → x1Scale=`(128, 8, 2)`，x2Scale=`(8, 256, 2)`，y=`(128, 256)`，yScale=`(128, 4, 2)`。

## 3. WeightNz 版差异（仅 x2 不同）

| 差异点 | ND 版 | WeightNz 版 |
| --- | --- | --- |
| x2 格式 | ND | FRACTAL_NZ |
| x2 维度 | 2-6 维 | 4-8 维 |
| x2 shape | `(batch, k, n)` / `(batch, n, k)` | transposeX2=true：`(batch, k1, n1, n0, k0)`，k0=32, n0=16；false：`(batch, n1, k1, k0, n0)`，k0=16, n0=32 |
| 维度约束 | - | `ceil(k/k0) = k1`，`ceil(n/n0) = n1` |
| x2 dtype | 5 种组合 | 仅 FLOAT8_E4M3FN / FLOAT4_E2M1（E5M2 仅 ND 版） |
| MXFP4 转置 | x1 支持转置 | x1 不支持转置（transposeX1 不能为 true） |

NZ 换算示例：m=5, k=64, n=128, transposeX2=true → x2 NZ 分块 `(k1, n1, n0, k0)` = (2, 8, 16, 32)。

## 4. 属性表

| 属性 | 默认值 | 说明 |
| --- | --- | --- |
| transpose_x1 / transpose_x2 | false | 转置标记 |
| group_size | 0 | 编码 `gsK \| gsN<<16 \| gsM<<32`；支持 `[0,0,0]`（自动 [1,1,32]）或 `[1,1,32]`（=4295032864） |
| activation_type | "gelu_tanh" | {"gelu_tanh", "gelu_erf"} |
| y_dtype | DT_FLOAT8_E4M3FN | 由 x1 隐式决定 |
| quant_mode | "mx" | 仅 "mx" |
| round_mode | "rint" | FP4："rint"/"floor"/"round"；FP8 仅 "rint" |
| scale_alg | 0 | FP4：0/2；FP8：0/1 |
| dst_type_max | 0.0 | 仅 scaleAlg=2 生效：0.0 或 6.0-12.0 |

## 5. dtype 组合表（ND 版 5 种）

| x1 | x2 | x1Scale | x2Scale | bias | y | yScale |
| --- | --- | --- | --- | --- | --- | --- |
| FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E4M3FN | FLOAT8_E8M0 |
| FLOAT8_E5M2 | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E5M2 | FLOAT8_E8M0 |
| FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E5M2 | FLOAT8_E8M0 |
| FLOAT8_E4M3FN | FLOAT8_E5M2 | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E4M3FN | FLOAT8_E8M0 |
| FLOAT4_E2M1 | FLOAT4_E2M1 | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT4_E2M1 | FLOAT8_E8M0 |

- MXFP4 场景：x1/x2 内轴必须为偶数且 k>2；y 的 N 维必须为偶数。
- x1/x2 支持最后两轴转置的非连续 Tensor；yScale 恒为 FLOAT8_E8M0。
