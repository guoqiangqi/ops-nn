# GroupedMatmulSituQuant

Ascend 950 融合算子：`MXFP8(E4M3) × MXFP4(E2M1) Grouped Matmul + Situ + 逐行 INT8 动态量化`。

当前接口只保留 MX 路线；历史 `x=INT8`、packed INT4 和 pre-expanded INT8 weight 路线已删除。

## 输入输出

| 张量 | 逻辑 shape | dtype | 说明 |
| --- | --- | --- | --- |
| `x` | `(totalM, K)` | FLOAT8_E4M3FN | 按 expert 拼接 |
| `weight` | `(E, K, N)` | FLOAT4_E2M1 | FRACTAL_NZ，物理顺序 `(E,K/32,N/16,16,32)`，每字节两个 FP4 |
| `deq_scale` | `(E,N,K/32)` | FLOAT8_E8M0 | scaleB；保留参数名以兼容 aclnn ABI |
| `per_token_scale` | `(totalM,K/32)` | FLOAT8_E8M0 | scaleA；也可用等价 `(M,K/64,2)` 连续存储 |
| `group_list` | `(E,)` | INT64 | `group_list_type=1` 时为每个 expert 的行数 |
| `y` | `(totalM,N/2)` | INT8 | Situ 量化结果 |
| `y_scale` | `(totalM,)` | FLOAT32 | 每行 `absmax / 127` |

约束：K、N 均为 64 的倍数；无 bias；支持 `group_list_type=0/1`。

## 执行流与流水

一次 mixed AIC/AIV launch 内包含两阶段：

```text
Stage-1:
  AIV: FP4 weight GM -> UB -> FP8 -> L1，并搬运 scaleB
       | CrossCoreSetFlag(tile ready)
       v
  AIC: x/scaleA GM -> L1，等待对应 weight/scaleB tile -> MX MMAD -> BF16 GM
       | completion credit 回给 AIV，复用 ping/pong L1/UB

  AscendC::SyncAll()

Stage-2:
  AIV: BF16 -> Situ -> absmax -> INT8 + row scale
```

Stage-1 的 AIV weight prologue 与 AIC MMAD 是 producer/consumer 流水，组件使用四个 UB 输入/输出槽、L1
双缓冲和跨核 flag/credit。GMM 与 Situ 之间仍有全核屏障，因此当前不是端到端两阶段流水；profiler 的
cube/vector engine 时间可重叠，但总耗时还包括屏障和 Stage-2。

## MX M-tail 修复

旧 tiling 复用了 S8S4 的 baseM 选择，`mx_m_tail_baseM` (`groups=[256,44], N=256`) 会产生组件样例未覆盖的
`M256×N256` tile。现在：

- 平均每 expert 不超过 256 行：`baseM=64`（`totalM<=16` 时为 16）；
- 大 prefill：继续 `baseM=256`。

因此 M=1024 业务 shape 和 m-tail 都走已上板使用的 M64 几何，而 21k、25k、512k 级 shape 仍保留 M256
吞吐配置。修改是否最终消除板端误差，必须以 regression suite 的 950 实测为准。

## 构建和验证

```bash
bash build.sh -R matmul/grouped_matmul_situ_quant -cu ascend950

# 边界精度，包括 empty experts、M tail、linear_beta=0
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite regression

# 一键验证全部业务 shape（最后两个需要数 GiB 内存）
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite all-business

# 边界 + 全部业务 shape
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite all

# 单 case / 性能
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --only business_m1024 --benchmark --warmup 20 --repeats 100
```

Pytest 可设置 `GMSQ_MX_SUITE=regression|business|all-business|all`。精度门限与既有 Situ 基线一致：
`y: rtol=0, atol=1`，`y_scale: rtol=5e-3, atol=1e-5`。
