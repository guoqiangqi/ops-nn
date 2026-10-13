# TransposeQuantBatchMatMul FP8 / HIFP8 Tensor API 切换 SRS

## 1. 文档信息

| 项目 | 内容 |
| --- | --- |
| 文档标题 | TransposeQuantBatchMatMul（TQBMM）FP8 / HIFP8 Tensor API 切换 SRS |
| 迭代/特性名称 | TQBMM FP8（K-C）与 HIFP8 由 HIGH_LEVEL 切换至 TENSOR_LEVEL（Blaze Tensor API Kernel） |
| 算子类型 | 单算子（量化矩阵乘 `transpose_quant_batch_mat_mul` / `TransposeQuantBatchMatMul`） |
| 主领域目录 | FullQuantization |
| 责任人 | huangkejie1647 |
| 更新时间 | 2026-10-13 |
| 文档版本 | v1.0 |
| 关联 STC | 暂无独立 STC 文档，测试资产见 §7；建议后续在 MMSkills `data/design/stc` 补齐并回链 |
| 关联需求单 | 无（随 TQBMM Tensor API 提交 `73d7ff1fb`、`e338756eb` 合入） |

---

## 2. 需求背景

### 2.1 背景

TQBMM 的输入 `x1` 物理布局为 `(M, B, K)`（`perm_x1=[1,0,2]`，M 轴非连续），输出 `y` 物理布局为 `(M, B, N)`。Ascend950（arch35 / DAV_3510）上算子支持 MXFP8、MXFP4、FP8（K-C）、HIFP8 四种精度模式。

- MXFP8 / MXFP4 已使用 TENSOR_LEVEL 的 Blaze Tensor API Kernel（ops-tensor `kernel_tqbmm_mx.h`）；
- FP8（K-C）与 HIFP8 仍使用 HIGH_LEVEL 的旧 Matmul API 内核（`TransposeQuantBatchMatMulAswKernel` / `TransposeQuantBatchMatMulAswBlock`，`op.Init` / `op.Process` 风格）。

两条内核路径并存带来维护成本：batch 遍历、scale 处理、写回逻辑各维护一套；且无法复用 ops-tensor `GemmUniversal` 的 BlockMmad / BlockEpilogue / Scheduler 组件，与 QBMM 系列 Tensor API 化后的工程状态不一致。

### 2.2 目标

- FP8（K-C）与 HIFP8 的 Host tiling 默认选择 `TQBMMApiLevel::TENSOR_LEVEL`，并新增对应 tiling key 模板组合；
- FP8 使用 **Mix 特化**（AIC+AIV）：AIC 完成 Cube 计算并经 L0C→UB 输出，AIV 完成 per-token × per-channel 反量化后写回 GM；
- HIFP8 使用 **Fixpipe Quant 特化**（仅 AIC）：由 fixpipe 完成 per-channel 反量化；
- 删除 tiling key 中 FP8 / HIFP8 的 HIGH_LEVEL 组合，算子入口不再走旧 ASW 内核；
- torch / aclnn 对外契约保持不变；torch 通路补齐 FP8（E5M2/E4M3FN）与 HIFP8（hifloat8 + uint64 scale）的入参与 dtype override 校验；
- ops-tensor 侧新增 `kernel_tqbmm.h`（MX / Mix / Fixpipe Quant 三个特化）、`NonContiguousType` dispatch 参数与 Epilogue batch 支持。

### 2.3 范围

- **包含**：ops-nn 内核 wrapper、tiling 路由与 key、torch 校验、UT/ST 资产与文档；ops-tensor Kernel / BlockMmad / Epilogue dispatch 改造。
- **不包含**：FP8 K=512、N=128 之外的新 shape 能力；baseM/baseN/baseK 与 L1 切分算法变更；bias 使能（bias 仍为预留参数，必须为 None）；MXFP8/MXFP4 行为变更；图模式融合 pass。

---

## 3. 方案简述

| 层次 | 要点 |
| --- | --- |
| Host | 复用既有参数校验；无新增外部入参 |
| Tiling | 四种精度模式统一 `apiLevel_ = TENSOR_LEVEL`；FP8 沿用 `MatMulV3TilingHelper::CalL1Tiling`，HIFP8 复用本地 `CalL1Tiling`；tiling key 新增 FP8/HIFP8 的 TENSOR_LEVEL 组合 |
| Kernel（ops-nn） | 新增 `transpose_quant_batch_mat_mul_mix.h`（FP8）与 `transpose_quant_batch_mat_mul_fixpipe_quant.h`（HIFP8）两个 Tensor API wrapper，实例化 ops-tensor `GemmUniversal` |
| Kernel（ops-tensor） | `kernel_tqbmm.h` 提供三个特化：MX / Mix（`KernelMmadMultiBlockTQBMMMx`）/ Fixpipe Quant（`KernelMmadMultiBlockTQBMMFixpipeQuant`），共享 3D batch 遍历与 tail round |
| 测试/交付 | torch e2e、ttk kernel ST、Host / Kernel UT、ops-tensor examples / UT 全链路覆盖 |

---

## 4. 数学定义与语义

以 batch 维每个切片为例：

- FP8（K-C，静态 per-token / per-channel）：

$$
y[m,n]=\Bigl(\sum_{k=0}^{K-1}x1[m,k]\cdot x2[k,n]\Bigr)\cdot x1Scale[m]\cdot x2Scale[n]
$$

- HIFP8（fixpipe per-channel）：

$$
y[m,n]=\Bigl(\sum_{k=0}^{K-1}x1[m,k]\cdot x2[k,n]\Bigr)\cdot x2Scale[n]
$$

`x2Scale` 为 64 位编码：**低 32 位存放 float32 的位模式**（如 1.0 为 `0x000000003F800000`），高 32 位无意义；int64 与 uint64 均按 64 位**位模式**解释，不是数值语义，禁止传入数值语义整数。

布局约定（与 Kernel 实现一致，详见 ops-tensor `docs/API/gemm/kernel/kernel_tqbmm.md`）：

- `x1`：物理 `(M, B, K)`，M 轴非连续，`aMStride = batch * k`、`aBatchStride = k`；
- `x2`：`perm_x2=[0,1,2]` 为 `(B, K, N)`，`perm_x2=[0,2,1]` 为 `(B, N, K)`；
- `y`：物理 `(M, B, N)`（`perm_y=[1,0,2]`），B 嵌在 M 平面内：B 步长 `= N`、M 步长 `= B * N`；
- `x2Scale`（FP8，float）`(N,)`、HIFP8（uint64）`(N,)`，均跨 batch 共享。

---

## 5. 输入输出规格

### 5.B.1 输入规格

| 输入项 | FP8（K-C） | HIFP8 | 说明 |
| --- | --- | --- | --- |
| x1 | FLOAT8_E4M3FN / FLOAT8_E5M2，`(M,B,K)`，ND | HIFLOAT8（torch 侧以 uint8 承载），`(M,B,K)`，ND | FP8 两种 dtype 可任意组合；HIFP8 需通过 `x1_dtype` 指定 |
| x2 | FLOAT8_E4M3FN / FLOAT8_E5M2，`(B,K,N)`，ND | HIFLOAT8，`(B,K,N)` 或 `(B,N,K)`，ND | FP8 的 K/N 与 x1 一致；HIFP8 支持 `perm_x2=[0,2,1]` |
| bias | 必须为 None | 必须为 None（tiling 防御：若传入仅接受 FLOAT32） | 预留参数，当前不作为交付能力 |
| x1_scale | FLOAT32，`(M,)`，per-token | 不传（None） | HIFP8 的 x1 侧不参与反量化 |
| x2_scale | FLOAT32，`(N,)`，per-channel | UINT64（或 INT64 按位），`(N,)`，fixpipe per-channel | HIFP8 scale 为 float32 位模式 |
| group_sizes | 固定 `[0,0,0]` | 固定 `[0,0,0]` | |
| perm_x1 | `[1,0,2]` | `[1,0,2]` | 固定 |
| perm_x2 | `[0,1,2]` | `[0,1,2]` 或 `[0,2,1]` | |
| perm_y | `[1,0,2]` | `[1,0,2]` | 固定 |
| batch_split_factor | 1 | 1 | 仅支持 1 |

### 5.B.2 输出规格

| 输出项 | 说明 |
| --- | --- |
| shape | `(M, B, N)` |
| dtype | FLOAT16 / BFLOAT16；HIFP8 另支持 HIFLOAT8（dtype=34，T-C 组合，外部通路见 §12） |
| format | ND |

### 5.C dtype × format × 场景矩阵

| 场景 | x1 dtype | x2 dtype | x1_scale | x2_scale | y dtype | format | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP8（K-C） | E5M2 | E5M2 | FLOAT32 (M,) | FLOAT32 (N,) | FP16/BF16 | 全 ND | K=512、N=128 |
| FP8（K-C） | E4M3FN | E4M3FN | FLOAT32 (M,) | FLOAT32 (N,) | FP16/BF16 | 全 ND | K=512、N=128 |
| FP8（K-C） | E5M2 | E4M3FN | FLOAT32 (M,) | FLOAT32 (N,) | FP16/BF16 | 全 ND | K=512、N=128 |
| FP8（K-C） | E4M3FN | E5M2 | FLOAT32 (M,) | FLOAT32 (N,) | FP16/BF16 | 全 ND | K=512、N=128 |
| HIFP8 | HIFLOAT8 | HIFLOAT8 | None | UINT64 (N,) | FP16/BF16 | 全 ND | K/N 为正数即可 |
| HIFP8（T-C） | HIFLOAT8 | HIFLOAT8 | None | UINT64 (N,) | HIFLOAT8 | 全 ND | 输出 HIFLOAT8，见 §12 |
| MX（参照，本次不改动） | E4M3FN / FP4 | 同左 | E8M0 | E8M0 | FP16/BF16 | x2 可为 NZ（仅 MXFP8） | 维持现状 |

**注**：x1 与 y 不支持 FRACTAL_NZ；x2 的 FRACTAL_NZ 仅 MXFP8 支持。FP8 / HIFP8 通路仅 ND。

---

## 6. 约束条件

| 约束项 | 条件 | 说明 / 校验失败表现 |
| --- | --- | --- |
| K/N（FP8） | `K == 512 && N == 128` | tiling 报错 `The k-axis and n-axis of x2 must be 512 and 128` |
| K/N（HIFP8） | K、N 为正数，无对齐要求 | |
| transpose | `perm_x1=[1,0,2]`、`perm_y=[1,0,2]`；FP8 `perm_x2` 仅 `[0,1,2]`，HIFP8 支持 `[0,1,2]` / `[0,2,1]` | 非法取值 tiling 报错 |
| dtype 组合 | 必须命中 §5.C 支持列表 | tiling 报错 `The dtypes of x1, x2, x1Scale, x2Scale, y must be in the supported combinations` |
| scale 形状 | FP8：x1Scale `(M,)`、x2Scale `(N,)`；HIFP8：x1Scale 空、x2Scale `(N,)` | 维数/长度不符报错 |
| batch | x1 / x2 batch 轴一致，不支持广播 | |
| batch_split_factor | 仅 1 | 非 1 报错 |
| bias | 必须为空；HIFP8 tiling 防御校验仅接受 FLOAT32 | `HIFP8 only supports float32 bias` |
| 平台 | Ascend950（DAV_3510）；FP8 / HIFP8（非 MX）要求 `aivNum == aicNum * 2` | `IsCapable` 校验 |
| 空 Tensor | 不支持 | |
| x2_scale（HIFP8） | int64 / uint64 均按 64 位位模式解释；禁止传入数值语义整数 | torch 层 TORCH_CHECK 提示 |

---

## 7. 交付标准

| 交付范围 | 当前迭代 |
| --- | --- |
| 交付通路 | torch 单算子（`cann_ops_nn.transpose_quant_batch_mat_mul`）、aclnn 直调（`aclnnTransposeQuantBatchMatMul` / `aclnnTransposeQuantBatchMatMulWeightNz`）；图模式 |
| 动静要求 | 动态 shape（dynamic_mkn），沿用 V3 tiling |
| 精度标准 | FP8（K-C）：相对误差 ≤ 1e-3（双边，ttk 阈值 0.001）；HIFP8：FP16 输出 ≤ 1e-2、BF16 输出 ≤ 2e-2（ttk 阈值，HIFLOAT8 表示精度较低，最终以 golden 回归为准） |
| 性能标准 | 目标与 HIGH_LEVEL 旧路径持平：网络用例单点不劣化；泛化用例平均不劣化，单点劣化不超过 5% 或 20us、劣化比例不超过 10%（待性能回归回填，见 §12） |
| 功能 / 内存 | ttk kernel ST 全部 case 精度 / 内存 PASS；torch e2e 精度 PASS |
| 相关设计文档索引 | 本 SRS；ops-tensor `docs/API/gemm/kernel/kernel_tqbmm.md` |
| 维测相关索引 | Host / Kernel UT、`tests/st/arch35/ttk_*_st.csv`、torch e2e CSV |

---

## 8. 具体方案描述

### 8.1 通路 / 调用链

```
torch (cann_ops_nn.transpose_quant_batch_mat_mul)
  -> torch_extension (dtype override / 校验 / 输出推导)
    -> aclnnTransposeQuantBatchMatMul(/WeightNz)
      -> op_host tiling（精度模式判定 + tiling key）
        -> tiling key: (PERM_X1, PERM_X2, BATCH_SPLIT, PRECISION_MODE, API_LEVEL)
          -> op_kernel arch35 transpose_quant_batch_mat_mul.cpp
            -> Blaze::Gemm::Kernel::GemmUniversal（ops-tensor kernel_tqbmm.h 特化）
```

### 8.2 Tiling

- **API level**：`DoOpTiling()` 入口即置 `apiLevel_ = TQBMMApiLevel::TENSOR_LEVEL`，随后按 `IsMXFP4 → IsMxFp8 → IsHIFP8 → else(FP8)` 顺序判定精度模式；
- **L1 切分**：FP8 使用 `MatMulV3TilingHelper::CalL1Tiling`；HIFP8 复用 MX 同款本地 `CalL1Tiling()`（depth / stepK / scale factor 计算）；baseM / baseN / baseK 沿用现有 tiling 策略；
- **HIFP8 bias 校验**：`context_->GetOptionalInputShape(BIAS_IDX) != nullptr` 时要求 dtype 为 FLOAT32，否则报错返回；
- **tiling key 模板组合**（`ASCENDC_TPL_SEL`）：

| PRECISION_MODE | KERNEL_TYPE | PERM_X1 | PERM_X2 | API_LEVEL（本次后） |
| --- | --- | --- | --- | --- |
| MXFP8 | AIC_ONLY | `[1,0,2]` | `[0,1,2]` / `[0,2,1]` | TENSOR_LEVEL（原样） |
| MXFP4 | AIC_ONLY | `[1,0,2]` | `[0,1,2]` / `[0,2,1]` | TENSOR_LEVEL（原样） |
| HIFP8 | AIC_ONLY | `[1,0,2]` | `[0,1,2]` / `[0,2,1]` | TENSOR_LEVEL（本次由 HIGH_LEVEL 切换） |
| FP8 | MIX_AIC_1_2 | `[1,0,2]` | `[0,1,2]` | TENSOR_LEVEL（本次由 HIGH_LEVEL 切换） |

- **Host UT 期望 key 变化**（证明路由切换）：FP8 用例 `1 → 131073`；HIFP8 用例 `8193 → 139265`；
- **workspace**：无新增（`GetWorkspaceSize` 返回 `{0}`），Tiling 数据沿用 `BatchMatMulV3TilingData`。

### 8.3 Kernel

**ops-nn 侧（wrapper）**

| 精度模式 | 文件 | DispatchPolicy / Epilogue | 计算模式 |
| --- | --- | --- | --- |
| FP8 | `transpose_quant_batch_mat_mul_mix.h` | `MatmulWithScaleMix<…, KernelMmadMultiBlockTQBMMMx, NON_CONTIGUOUS_TYPE>` + `BlockEpilogueDequant` | AIC+AIV |
| HIFP8 | `transpose_quant_batch_mat_mul_fixpipe_quant.h` | `MatmulWithScaleFixpipeQuant<…, KernelMmadMultiBlockTQBMMFixpipeQuant, …, NON_CONTIGUOUS_TYPE>` + `BlockEpilogueEmpty` | 仅 AIC |

两者均使用 `BlockSchedulerQuantBatchMatmulV3`，并把 `BatchMatMulV3TilingData` 中的 `M/N/Ka/cBatchDimAll/baseM/baseN/baseK/stepKa/stepKb/dbL0C/l1BufferNum` 等映射为 `GemmUniversal::Params`。

**ops-tensor 侧（`kernel_tqbmm.h`）**

- 三个 `GemmUniversal` 特化共享 **3D batch 遍历 + per-batch tail round**（`TqbmmDetail::TraverseBatchTiles`）与布局 helper（`MakeBatchLayoutA/C`、`MakeBatchLayout`、`SetBL2Cache`）；
- 新增调度标签：`KernelMmadMultiBlockTQBMMMx`（Mix）、`KernelMmadMultiBlockTQBMMFixpipeQuant`（Fixpipe Quant）；
- `MatmulWithScaleMix` / `MatmulWithScaleFixpipeQuant` 增加 `NonContiguousType` 模板参数，`perm_x1 == 1` 时置 `NON_CONTIGUOUS_TYPE_PERM_X1`，BlockMmad 据此按 M 轴非连续遍历 A；
- `BlockEpilogueDequant` 增加 `batch` 参数，Mix 写回 offset：`offsetC = mPos * batch * n + batchIdx * n + nPos`，UB→GM row pitch 使用 `n * batch`，保证 `(M,B,N)` 布局在 B>1 时输出正确。

**执行流程**

- FP8（Mix）：
  1. AIC：GM→L1→L0，MMAD 输出 FP32 L0C，经 fixpipe L0C→UB；
  2. AIC / AIV 以 `NotifyVector` / `WaitForVector`、`NotifyCube` / `WaitForCube` 同步；
  3. AIV：读 UB 中间结果，执行 `y = acc * x1Scale[m] * x2Scale[n]`（`BlockEpilogueDequant`），转 FP16 / BF16 写回 GM `(M,B,N)`。
- HIFP8（Fixpipe Quant）：
  1. 仅 AIC：GM→L1→L0 → MMAD → fixpipe 读 uint64 编码 scale，per-channel 反量化并写回；
  2. AIV 核直接返回（由 AIC_ONLY 模板与 kernel 类型保证）。

**历史问题防回归（实现注意）**

| 项 | 约定 |
| --- | --- |
| A 布局 | `perm_x1=[1,0,2]`：`aMStride = batch * k`，不得按连续 `[B,M,K]` 解释 |
| C 布局 | 物理 `(M,B,N)`：B 步长 `= N`、M 步长 `= B*N`；不得按 `[B,M,N]` 写回 |
| Mix 写回 | `offsetC = mPos * batch * n + batchIdx * n + nPos`；UB→GM row pitch `n * batch` |
| scale 布局 | FP8 x2Scale `(N,)`、HIFP8 `(N,)` 跨 batch 共享，不得按 `[B,N]` 索引 |
| AIC→AIV 同步 | 仅当 L0C→UB 完成后才能通知 AIV，避免读未完成数据 |

### 8.4 Torch / ACLNN 适配

- **torch schema 不变**（`dtype / bias / x1_scale / x2_scale / group_sizes / perm_x1 / perm_x2 / perm_y / batch_split_factor / x1_dtype / x2_dtype / x1_scale_dtype / x2_scale_dtype`）；
- Python 侧放宽输入校验：接受 `float8_e4m3fn` / `float8_e5m2`、FP4（acl override）、HIFP8（acl override）；
- csrc 按 scale dtype 判定模式：E8M0 → MX；uint64 / int64 → HIFP8；float → FP8；HIFP8 的 int64 与 uint64 均按位模式转为 aclnn 的 uint64 参数；
- 输出 dtype：1 → FP16、27 → BF16、34 → HIFLOAT8（torch 侧以 uint8 承载）；
- aclnn 无新增接口，复用 `aclnnTransposeQuantBatchMatMul` 与 `aclnnTransposeQuantBatchMatMulWeightNz`。

### 8.5 代码片段（路由条件）

```cpp
constexpr bool isMxfp8 = std::is_same_v<DTYPE_X1, __fp8e4m3> && std::is_same_v<DTYPE_X2_SCALE, __fp8e8m0>;
constexpr bool isMxfp4 = std::is_same_v<DTYPE_X1, __fp4e2m1x2> && std::is_same_v<DTYPE_X2_SCALE, __fp8e8m0>;
constexpr bool isHifp8 = std::is_same_v<DTYPE_X2_SCALE, uint64_t>;
constexpr bool isFp8 = !isMxfp8 && !isMxfp4 && !isHifp8;

if constexpr (API_LEVEL == TENSOR_LEVEL && (isMxfp8 || isMxfp4)) { /* MX 特化 */ }
else if constexpr (API_LEVEL == TENSOR_LEVEL && isHifp8) { /* Fixpipe Quant 特化 */ }
else if constexpr (API_LEVEL == TENSOR_LEVEL && isFp8) { /* Mix 特化 */ }
```

---

## 9. 软件设计与接口总览

### 9.1 模块职责

| 模块 | 说明 |
| --- | --- |
| Host / Tiling | 参数校验、精度模式判定、tiling key 选择；不改切分算法 |
| Kernel（ops-nn） | FP8 / HIFP8 Tensor API wrapper，组装 `GemmUniversal::Params` |
| Kernel（ops-tensor / Blaze） | `kernel_tqbmm.h` 三个特化 + BlockMmad / Epilogue / Scheduler |
| Torch | dtype override、校验、输出推导、aclnn 调用 |
| 测试 | Host / Kernel UT、ttk kernel / e2e ST |

### 9.2 接口列表

| 接口项 | 说明 |
| --- | --- |
| Torch API | `cann_ops_nn.transpose_quant_batch_mat_mul`（schema 不变） |
| Aclnn API | `aclnnTransposeQuantBatchMatMul`、`aclnnTransposeQuantBatchMatMulWeightNz` |
| Tiling 数据结构 | `BatchMatMulV3TilingData`（复用） |
| Kernel entry | `transpose_quant_batch_mat_mul<PERM_X1, PERM_X2, BATCH_SPLIT, PRECISION_MODE, API_LEVEL>` |
| Kernel wrapper | `TqbmmMixTensorApiKernel`（FP8）、`TqbmmFixpipeQuantTensorApiKernel`（HIFP8） |
| Blaze Kernel | `GemmUniversal`（`KernelMmadMultiBlockTQBMMMx` / `KernelMmadMultiBlockTQBMMFixpipeQuant`） |

---

## 10. 错误码与日志

| 场景 | 日志关键字（英文） | 触发条件 |
| --- | --- | --- |
| HIFP8 bias dtype 非法 | `HIFP8 only supports float32 bias` | 传入非 FLOAT32 bias |
| dtype 组合不支持 | `The dtypes of x1, x2, x1Scale, x2Scale, y must be in the supported combinations` | §5.C 未命中 |
| FP8 K/N 非法 | `The k-axis and n-axis of x2 must be 512 and 128` | FP8 非 K=512 / N=128 |
| perm 非法 | `The value of permX1/permX2 must be …` | perm 取值非法 |
| scale 形状非法 | `The shape of x1Scale/x2Scale must be …` | scale 维数 / 长度不符 |
| torch HIFP8 scale 非法 | `x2_scale must carry the uint64 bit pattern (int64 is reinterpreted bitwise)` | HIFP8 传入非 uint64 / int64 scale |

---

## 11. 外部依赖

| 依赖项 | 内容 | 影响级别 |
| --- | --- | --- |
| CANN / AscendC | Tensor API（`asc::te::*`）与 Blaze Kernel 框架；CANN 9.2.0 及之后 | 高 |
| ops-tensor | `kernel_tqbmm.h`、`block_mmad_a8w8_mix.h`、`block_mmad_a8w8_fixpipe_quant.h`、`block_epilogue_dequant.h`、`dispatch_policy.h`；提交 `1089fa7`（add tqbmm hifp8&fp8 tensor api） | 高 |
| 硬件 | Ascend950PR / 950DT（DAV_3510，arch35） | 高 |
| 测试框架 | ttk kernel / e2e ST、op kernel UT；HIFP8 golden 二进制需随源码同步更新 | 高 |
| 关联代码提交 | ops-nn `73d7ff1fb`（add tqbmm hifp8&fp8 tensor api）、`e338756eb`（HIFP8 x2_scale int64 按位语义） | - |

---

## 12. 待确认事项

1. **HIFP8 ttk golden 更新**：HIFP8 内核 ST 用例存在 `BINARY_MATCH_FAILURE`（源码变更后内核二进制与预置 golden 不一致；memory check 全 PASS、无精度数值失败），需按 ttk golden 更新机制重新生成；owner 待定。
2. **FP8 Mix 内核 UT 在 CPU 仿真崩溃**：`test_transpose_quant_batch_mat_mul.cpp` 的 `fp8_tensor_level` 用例在 dav_3510 serial CPU sim 下 SIGSEGV（`asc_copy_l0c2ub_impl → FixpipeUbPv → PemBuf::pv_write`），真机 ttk 全过，判断为 MIX fixpipe 仿真配置限制而非语义问题；待 CANN / cpudebug 侧确认；owner 待定。
3. **T-C（x1Scale 标量、输出 HIFLOAT8 / dtype=34）外部通路是否开放**：tiling dtype 支持列表已包含该组合（Host UT 亦有覆盖），但 torch 文档要求 `x1_scale=None`；需与接口 owner 确认 aclnn / torch 是否开放。
4. **性能验收数据**：网络用例与泛化用例实测（相对 HIGH_LEVEL 旧路径）待回填 §7。
5. **STC 关联**：本特性暂无 MMSkills `data/design/stc` 下的独立 STC 文档，建议按 §7 测试资产补齐 STC 并回链本 SRS。

---

## 13. 修订记录

| 版本 | 日期 | 作者 | 说明 |
| --- | --- | --- | --- |
| v1.0 | 2026-10-13 | huangkejie1647 | 初稿：TQBMM FP8 / HIFP8 Tensor API 切换 |

---

## 附录 A：与 STC 的交叉检查清单

- [ ] 每个「必选/可选」输入在 STC 中有至少一条用例（含 null / 非法路径）。
- [ ] dtype × format 矩阵中每一格要么有 happy path，要么在约束中明确禁止并有用例命中报错。
- [ ] Tiling 准入条件在 STC「环境/限制」或白盒用例中有对照。
- [ ] 精度 / 性能交付标准在 STC 或 CI 描述中可追溯到具体阈值或 job。
