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
| weight | (E, K, N) | INT4 / INT8 | FRACTAL_NZ | INT4 为 legacy C0=64 KN-NZ 兼容路径；INT8 为模型加载时预展开的 C0=32 NZ 快路径，跳过每次 Stage-0 |
| deq_scale | (E, 1, N) | UINT64 | ND | fp32 scale 在低 32 位，bit46=1 选 M1 量化模式（编码见示例 `EncodeFixpipeScale`），KGroupCount=1（per-channel） |
| per_token_scale | (totalM,) | FLOAT | ND | |
| group_list | (E,) | INT64 | ND | group_list_type=1 为 length 型 |
| y | (totalM, N/2) | INT8 | ND | |
| y_scale | (totalM,) | FLOAT | ND | |

MX 分支使用同一接口：`x=FLOAT8_E4M3FN`、`weight=FLOAT4_E2M1`，
`deq_scale` 解释为 E8M0 scaleB，`per_token_scale` 解释为 E8M0 scaleA。首版要求
K/N 均为 64 的倍数，weight 使用 ops-tensor grouped MX A8W4 的 ZN packed 布局。
Torch 入口必须传 `weight_dims=(E,K,N)`。

属性：`beta`(4.0)、`linear_beta`(25.0)、`activate_left`(true)、`group_list_type`(1)。

## 实现结构（单 launch 三段式，MIX_AIC_1_2）

```
stage-0  AIV   Int4WeightToInt8Preprocess：INT4 NZ(C0=64) → INT8 NZ workspace
                legacy NZ 路径每次批量处理 56 个连续 K-block，并跳过 group_list 中的空专家
         --- SyncAll<false>() + pipe.Reset() ---
stage-1  AIC+AIV  Blaze GemmUniversal(fixpipe-quant)：
                MatmulWithScaleFixpipeQuant + BlockMmad<int8, tuple<int8,uint64>, NZ>
                + BlockEpiloguePerTokenScale<bfloat16_t, half> + BlockSchedulerGmmSwatWithTailSplit
         --- SyncAll() ---
stage-2  AIV   GmsqSituQuantKernel（vllm-ascend dequant_situ_quant K3 BF16 移植，
                Tanh 两处改 out-of-place）：整行 Situ + absmax/127 动态量化
```

MX 模式用 `GroupedWeightPrologueMx + GmmWeightQuantMxKernel` 替换 stage-0/1：权重只在
tile 级解包到 L1，不产生整权重 INT8 workspace；它仍输出 BF16 `gmmOut` 给原 stage-2。

当 weight 为预展开 INT8 C0=32 NZ 时，Stage-0 和第一个 barrier 整体跳过，Blaze 直接读取
常驻权重。Torch 路径可以在模型加载时调用 `prepack_int8_nz_weight(...)`
生成该布局。输入既可以是逻辑 `(E,K,N)` INT8 权重，也可以是现有
INT4 `int32` carrier。建议在 CPU/离线加载阶段完成转换，再将结果移到 NPU。
预展开值需在推理期间复用，不应在 forward 热路径重复生成。

```python
from cann_ops_nn.ops.matmul.grouped_matmul_situ_quant import (
    grouped_matmul_situ_quant,
    prepack_int8_nz_weight,
)

# model init: logical_w8 为 (E,K,N) int8，值域 [-8,7]
weight_nz_int8 = prepack_int8_nz_weight(logical_w8)

# 或直接从现有 (E,ceil(N/64),ceil(K/16),16,8) int32 carrier 转换：
# weight_nz_int8 = prepack_int8_nz_weight(weight_carrier, weight_dims=(E, K, N))

# forward: 复用 weight_nz_int8，不再做 INT4 -> INT8 Stage-0
y, y_scale = grouped_matmul_situ_quant(
    x, weight_nz_int8, deq_scale, per_token_scale, group_list,
    weight_dims=(E, K, N),
)
```

M=1024/E=14/K=3584/N=6144 在 Ascend950 的同进程 NPU Event A/B 结果：

| weight 路径 | carrier | 常驻 | latency |
| --- | --- | ---: | ---: |
| packed INT4 兼容路径 | `int32 (14,96,224,16,8)` | 147 MiB | 426.587 us |
| pre-expanded INT8 快路径 | `int8 (14,192,224,16,32)` | 294 MiB | 242.979 us |
| A3 融合前基线 | W4A8/MSD | - | 279 us |

快路径相比 packed 路径降低 183.608 us（43.04%），并比 A3 基线快
36.021 us（12.91%）。`prepack_int8_nz_weight` 必须只在模型加载/初始化期调用，
forward 必须复用同一个常驻 INT8 NZ tensor。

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
op_kernel/arch35/gmsq_int4_weight_to_int8_preprocess.h   # 基于 ops 仓，增加 K-block 批处理/空专家裁剪
op_kernel/arch35/gmsq_gmm_blaze.h                        # 段1 Blaze 组装
op_kernel/arch35/gmsq_dsq_kernel.h                       # 段2 K3 移植
op_kernel/arch35/grouped_matmul_situ_quant.cpp           # 混合核入口
op_api/grouped_matmul_situ_quant.{h,cpp}                 # l0op 层
op_api/aclnn_grouped_matmul_situ_quant.{h,cpp}           # aclnn 两段式
examples/arch35/test_aclnn_grouped_matmul_situ_quant.cpp # 端到端示例（含 weight 打包与 deqScale 编码演示）
torch_extension/__init__.py                              # torch 扩展（参考 quant_matmul_activation_quant 模式）
torch_extension/grouped_matmul_situ_quant.py             # OpBuilder + torch.ops 注册（PrivateUse1）
torch_extension/csrc/grouped_matmul_situ_quant.cpp       # aclnnGroupedMatmulSituQuant pybind 封装
tests/ut/op_host/test_grouped_matmul_situ_quant_tiling.cpp
tests/st/test_grouped_matmul_situ_quant_precision.py     # Python 精度验证（torch_extension 方式）
```

## 精度验证（Python，torch_extension 方式）

`tests/st/test_grouped_matmul_situ_quant_precision.py` 以 torch_extension 方式（参考
`matmul/quant_matmul_activation_quant/torch_extension`）调用 aclnn，Golden 为两算子 golden 串联：

```
GMM 段（ops-transformer gmm A8W4 WeightNZ / ops-tensor Blaze fixpipe-quant 数值序）:
    acc  = Σ_k x[m,k]·w8[e,k,n]                     (int32 精确)
    fix  = fp16(acc_f32 × deqScaleF32[e,n])          (FixPipe M1, half)
    gmm  = bf16(fp32(fix) × perTokenScale[m])        (epilogue CAST_RINT)
Situ 段（vllm-ascend dequant_situ_quant K3 BF16 动态量化参考实现，逐字移植）:
    gate = β·tanh(gate/β)·sigmoid(gate);  up = βl·tanh(up/βl)
    yScale = absmax(situ)/127 (全零行取 1.0);  y = rint(situ/yScale) 三跳 cast
```

**精度标准严格对齐 vllm-ascend `tests/e2e/nightly/.../test_dequant_situ_quant.py`：**

| 输出 | 判据 |
| --- | --- |
| y (INT8) | `assert_close(actual, expected, rtol=0, atol=1)` |
| y_scale (FLOAT) | `assert_close(actual, expected, rtol=5e-3, atol=1e-5)` |

```bash
# ① 编译并安装算子（950）
bash build.sh -R matmul/grouped_matmul_situ_quant -cu ascend950

# ②（可选，wheel 模式）构建并安装 torch 扩展包
cd torch_extension
TORCH_EXTENSION_OPS=grouped_matmul_situ_quant python setup.py bdist_wheel
pip install --force-reinstall dist/cann_ops_nn_*.whl

# ③ 运行精度验证（无 wheel 时脚本自动 JIT 编译本算子 csrc）
pytest -sv matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py
# MXFP8 x MXFP4：默认跑三个精度边界，以及真实 E/K/N 的 M=1/128/512/1024：
pytest -sv matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  -k mxfp8_mxfp4
# 验证预展开 INT8 NZ 快路径（三个边界精度 case + M=1024 业务 shape）：
pytest -sv matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py::test_grouped_matmul_situ_quant_preexpanded_weight
# 同一业务 shape 直接对比 packed INT4 兼容路径与 pre-expanded INT8 低延迟路径
# prepack/H2D 在 NPU Event 计时区间之外，输出会显式打印 weight dtype/shape/常驻大小：
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --benchmark --only business_decode_1024 --weight-path both --warmup 10 --repeats 50
# 含大 shape（21504 / 25600 行）：
GMSQ_RUN_LARGE=1 pytest -sv matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py
# MX 全业务 shape（含 516096 / 512000，需足够 NPU workspace）：
GMSQ_RUN_FULL=1 pytest -sv matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  -k mxfp8_mxfp4
```

覆盖：example 小 shape 复算、单专家、单行、空专家、非均匀 groupList、baseM 尾块、
linear_beta=0 / activate_left=False 分支、宽 N=3072、业务 shape（1024×3584×6144×14，
默认跑；21504/25600 走 `GMSQ_RUN_LARGE`；516096/512000 走 `GMSQ_RUN_FULL`，
需 ~6GB 主机内存与 ~6.4GB NPU workspace）。MX 额外默认覆盖完整
E=14/K=3584/N=6144 的 M=1/128/512/1024 小 M 扫描，并复用三个精度回归边界。
失败时脚本按专家段/行带输出
`[FAIL-DETAIL]` 诊断，用于区分
块覆盖（整段错）、数值（散点差）与 scale 路径问题。

### 已知问题修复记录（板 1 轮，2026-10）

首轮上板 `uneven_groups` / `linear_beta_off` / `activate_right` 精度失败。失败用例的
tiling baseM 恰为 {32, 48}（totalM ∈ (16,48]）、baseN=128——均为上游 S8S4 fixpipe-quant
生产路径从未运行的 tile 几何。当前业务 `M=1024,E=14` 按平均 expert M 选
baseM=64，更大 M 选 256；N=6144 选 baseN=256。
通过用例全部落在已验证网格 {16,64,256}×{64,256}。修复：tiling 将 baseM/baseN
吸附到已验证网格（`SnapBaseMToValidatedGrid`/`SnapBaseNToValidatedGrid`），
已通过 shape 的 tiling 逐字节不变（调度器每组重算 curBaseM，吸附只影响 L1/L0
槽位、epilogue UB 与 per-core workspace 步长）。同时补齐基线同款 AIC:AIV=1:2
核比校验。详见 `ops-nn/Anotes/lanqu/fix_bugs/2026-10-09_gmsq_python_precision_verify.md`。

### Situ 动态量化精度对齐（2026-10-14，待上板回归）

`empty_experts` / `m_tail_baseM` / `linear_beta_off` 在 packed INT4 和预展开
INT8 上同样失败，证明问题不在 Stage-0 解包。前一版针对“末 expert
单 tile tail split”的 workaround 上板后也没有解决问题，已撤销并恢复
ops-tensor 原生调度器。

第一轮“恢复第二次 `WholeReduceMax`”的假设上板后没有解决问题。继续
检查同仓 `quant/dequant_situ_quant` 的小 shape 修复提交 `90360d838` 后确认：
维护版恰好删除了该额外归约，并使用专用 `AscendC::Sigmoid` 与原地 `Tanh`。
融合 Stage-2 现已对齐这一计算序，temp UB 从 `4*H float` 回到 `2*H float`。
注意：独立 `quant/dequant_situ_quant` 的 OpDef 只注册 910B/910_93，不支持
arch35；此处只参考其计算逻辑。`Sigmoid` 底层 API 本身明确支持 3510，
950 仍由融合算子内部的 arch35 kernel 执行。
完整证据、旧假设修正和上板命令见 `Anotes/sg/1014/analysis_and_plan.md`。

### 小 shape 性能优化（2026-10-13）

原 legacy INT4 预处理在业务 shape 上产生 301056 个细粒度 work item，导致约 1977 us
的小 M 固定下限。首轮将 32 个 K-block 合并处理后，实测下限降到约 330 us；
当前进一步使用 56 block/批，并提供模型加载时预展开 INT8 快路径；
M=1024 实测 242.979 us，已优于 A3 基线 279 us。完整定位、
原理、实测表、与 A3 基线的差异和剩余局限见
`Anotes/sg/1012/02_small_shape_performance_optimization.md`。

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
