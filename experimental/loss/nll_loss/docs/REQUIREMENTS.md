# NLLLoss 需求分析（ascend910b）

## 1. 功能
负对数似然损失（Negative Log-Likelihood Loss）。对标 `torch.nn.functional.nll_loss`，语义/接口对标已提升 ascend950 版 `loss/nll_loss`。

## 2. 输入 / 输出 / 属性
- 输入
  - `x`（self）：REQUIRED，dtype ∈ {FLOAT, FLOAT16, BF16}，Format ND。shape `[N, C]` 或 `[C]`（C=类别数）。
  - `target`：REQUIRED，dtype ∈ {INT32, INT64, UINT8}，类别索引，取值 [0, C-1] 或 == ignore_index。shape `[N]`（当 x=[N,C]）或标量/`[1]`（当 x=[C]）。
  - `weight`：OPTIONAL，dtype 同 x，shape `[C]`，每类别权重；缺省视作全 1。
- 属性
  - `reduction`：OPTIONAL string ∈ {"none","mean"(默认),"sum"}。
  - `ignore_index`：OPTIONAL int，默认 -100；等于该值的 target 样本不计入。
- 输出
  - `y`：dtype 同 x。reduction=none → `[N]`；否则为标量（0 维）。
  - `total_weight`：dtype 同 x，标量，= 参与计算的权重和。

## 3. 数学语义（逐样本 n）
- 记 t = target[n]，w[t] = weight 存在时取 weight[t]，否则 1。
- t == ignore_index → loss_n = 0，wsum_n = 0。
- 否则 → loss_n = -w[t] * x[n, t]，wsum_n = w[t]。
- total_weight = Σ_n wsum_n。
- none → y_n = loss_n。
- sum  → y = Σ_n loss_n；total_weight 同上。
- mean → y = (Σ_n loss_n) / total_weight；total_weight 同上。
  - 边界：total_weight == 0（全部被 ignore）时，与 torch 对齐：mean → y = 0（0/0 置 0），total_weight = 0。

## 4. dtype 组合矩阵（对标已提升算子）
| x/weight/y/total_weight | target |
|---|---|
| FLOAT | INT32 / INT64 / UINT8 |
| FLOAT16 | INT32 / INT64 / UINT8 |
| BF16 | INT32 / INT64 / UINT8 |

**关键接口事实（来自已提升 op_api，接口真值源）**：aclnn L2 层对 910b(DAV_2201) 会做归一化后再入 AICore kernel：
- self 提升：BF16 → BF16，其余(FP16/FP32) → FLOAT；1D→2D（Unsqueeze）。
- target 提升：INT64 → INT64，其余(INT32/UINT8) → INT32。
- weight cast 到与 self 相同 promote dtype，且 aclnn 层要求 weight 非空。
=> **op_kernel 侧对 910b 实际只需处理：x/weight ∈ {FLOAT, BF16}，target ∈ {INT32, INT64}，且恒为 2D [N,C]、target [N]**。
（op_api AICore dtype 支持表 910b = {FLOAT, BF16}，与此一致。）

## 5. 错误码（aclnn，移植已提升实现）
- 空指针 → ACLNN_ERR_PARAM_NULLPTR。
- dtype 不支持 / weight dtype 与 self 不一致 / out 无法 cast → ACLNN_ERR_PARAM_INVALID。
- reduction ∉ [0,2] → ACLNN_ERR_PARAM_INVALID。
- shape 非法（self 非 1D/2D、target 维度不匹配、weight 非 [C]、out shape 不符）→ ACLNN_ERR_PARAM_INVALID。

## 6. 精度标准
- FLOAT：rtol/atol 参照 `ops-precision-standard`（约 1e-4 相对，reduction=sum/mean 累加放宽按元素数）。
- FLOAT16/BF16：万分之几～千分之几量级相对误差；以 torch golden（fp32 计算后 cast）对齐，采用社区 MARE/MERE 标准。
- golden：`torch.nn.functional.nll_loss`。

## 7. 性能目标（软目标，非硬门禁）
- 目标：ascend910b kernel 端到端耗时 ≤ 基线 0.6×。基线 = 已部署内置 aclnn `aclnnNLLLoss` 组合路由（rung 2；env-switch host wall-clock 统一口径）。
- ≥8 组代表性 (shape,dtype)，逐例上报 custom_avg/baseline_avg；未达标说明原因不阻断。
- 本仓 ascend950 实现无法在 910b 计时，不作基线。
- **实测达成（Step 4.5 调优后）**：custom/baseline **geomean 0.519 ≤ 0.60（达成）**。9 组代表性用例中 7 组 ≤0.60、全部大 N（N≥20000）用例达标（0.32–0.575×）；未达标 2 组均为小 N(N=256)，受 aclnn 两段式 launch 固定地板主导（非 kernel）。调优前 geomean 为 1.37（详见 docs/performance-report.md）。

## 8. 裁剪（迭代范围）
- 归约范式（gather + reduce）。只做 Tensor 版，不做 Scalar/Inplace。
- 迭代一：x=[N,C] 常规场景（reduction 三态 + weight present + ignore_index）。
- 后续边界：空 tensor / x=[C] 单样本 / weight 缺省。
