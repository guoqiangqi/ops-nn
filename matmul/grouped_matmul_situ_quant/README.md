# grouped_matmul_situ_quant

融合算子：MoE W4A8 Grouped Matmul + Situ 激活 + 逐行动态 INT8 量化（ascend950 / arch35）。

## 功能

```
gmmOut[m, n] = bf16( half(Σ_k x[m,k]·w8[e,k,n] · deqScaleF32[e,n]) · perTokenScale[m] )
gate = gmmOut[:, :N/2], up = gmmOut[:, N/2]        (activate_left = true)
yF32  = β·tanh(gate/β)·σ(gate) · βl·tanh(up/βl)    (β=4.0, βl=25.0)
yScale[m] = max_n |yF32[m,n]| / 127                (全零行取 1.0)
y = rint(yF32 / yScale)                            (三跳 cast，与 vllm-ascend dequant_situ_quant 一致)
```

无 bias 输入：INT4→INT8 解包路线上 bias 由上游 MSD 框架以 weightAssistMatrix 形式离线折算。

## 输入/输出

| 名称 | shape | dtype | format | 说明 |
| --- | --- | --- | --- | --- |
| x | (totalM, K) | INT8 | ND | 按专家顺序拼接的激活 |
| weight | (E, K, N) | INT4 | FRACTAL_NZ | 逻辑 shape；数据为 legacy C0=64 KN-NZ int4 布局（torch int32 5D (E, ceil(N/64), ceil(K/16), 16, 8) 载体重解释，零字节搬移） |
| deq_scale | (E, 1, N) | UINT64 | ND | fp32 scale 在低 32 位，bit46=1 选 M1 量化模式（编码见示例 `EncodeFixpipeScale`），KGroupCount=1（per-channel） |
| per_token_scale | (totalM,) | FLOAT | ND | |
| group_list | (E,) | INT64 | ND | group_list_type=1 为 length 型 |
| y | (totalM, N/2) | INT8 | ND | |
| y_scale | (totalM,) | FLOAT | ND | |

属性：`beta`(4.0)、`linear_beta`(25.0)、`activate_left`(true)、`group_list_type`(1)。

## 实现结构（单 launch 三段式，MIX_AIC_1_2）

```
stage-0  AIV   Int4WeightToInt8Preprocess：INT4 NZ(C0=64) → INT8 NZ workspace
         --- SyncAll<false>() + pipe.Reset() ---
stage-1  AIC+AIV  Blaze GemmUniversal(fixpipe-quant)：
                MatmulWithScaleFixpipeQuant + BlockMmad<int8, tuple<int8,uint64>, NZ>
                + BlockEpiloguePerTokenScale<bfloat16_t, half> + BlockSchedulerGmmSwatWithTailSplit
         --- SyncAll() ---
stage-2  AIV   GmsqSituQuantKernel（vllm-ascend dequant_situ_quant K3 BF16 移植，
                Tanh 两处改 out-of-place）：整行 Situ + absmax/127 动态量化
```

组装来源：ops 仓 `gmm/grouped_matmul` arch35 `gmm_s8s4_perchannel_tensor_api.h`（段1）+
vllm-ascend `csrc/moe/dequant_situ_quant` K3（段2）。分析过程见
`ops-nn/Anotes/gmm_situ_new/migration/`。

## 文件清单

```
CMakeLists.txt
op_graph/grouped_matmul_situ_quant_proto.h
op_host/grouped_matmul_situ_quant_def.cpp
op_host/grouped_matmul_situ_quant_infershape.cpp
op_host/op_tiling/grouped_matmul_situ_quant_tiling.{h,cpp}
op_kernel/arch35/grouped_matmul_situ_quant_tiling_data.h
op_kernel/arch35/gmsq_int4_weight_to_int8_preprocess.h   # 移植自 ops 仓
op_kernel/arch35/gmsq_gmm_blaze.h                        # 段1 Blaze 组装
op_kernel/arch35/gmsq_dsq_kernel.h                       # 段2 K3 移植
op_kernel/arch35/grouped_matmul_situ_quant.cpp           # 混合核入口
op_api/grouped_matmul_situ_quant.{h,cpp}                 # l0op 层
op_api/aclnn_grouped_matmul_situ_quant.{h,cpp}           # aclnn 两段式
examples/arch35/test_aclnn_grouped_matmul_situ_quant.cpp # 端到端示例（含 weight 打包与 deqScale 编码演示）
tests/ut/op_host/test_grouped_matmul_situ_quant_tiling.cpp
```

## 构建与测试

```bash
# 单算子编译（950）
bash build.sh -R matmul/grouped_matmul_situ_quant -cu ascend950
# host tiling UT
# ENABLE_TEST=ON + OP_HOST_UT
```

## 已知风险 / 后续

- R1：uint64 deqScale 高 32 位编码——按 ops-tensor UT `FIXPIPE_SCALE_ONE=0x000040003F800000ULL`
  约定实现（低 32=fp32、bit46=1）；上板前先跑 ops-tensor UT `test_gmm_fixpipe_quant` 双保险。
- 段1 与段2 复用同一 TPipe（预处理 Reset 后由段2 重新 InitBuffer）：模式与
  swiglu_quant_v2 单 kernel 两段一致，若集成发现 UB 分配异常，回退方案为拆两次 launch。
- 段2 为整行常驻 UB 模型：N 需满足 `2N + 12·(N/2) + 32 + 1024 ≤ UB`（950 UB 256KB → N ≤ ~34000）。
