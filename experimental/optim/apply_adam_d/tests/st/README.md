# ApplyAdamD C++ ST 测试工程

基于测试设计 `docs/TEST.md`（真值源 `docs/spec.yaml`）开发的 C++ 原生系统测试工程，
端到端验证 ApplyAdamD（Adam 单步原地更新）计算正确性与精度。

> 算子无 aclnn L2 接口（TF/GE 风格图模式算子）。Real 模式经 **GE 图模式（GEIR）** 下发，
> 参考 `optim/apply_adam_d/examples/test_geir_apply_adam_d.cpp`。

## 目录结构

```
tests/st/
├── test_apply_adam_d.cpp   # C++ ST 主程序（CSV 驱动 + CPU golden + MERE/MARE 比对 + 异常检测）
├── CMakeLists.txt          # 构建配置（-DUSE_MOCK 切换 Mock/Real）
├── run.sh                  # 执行脚本（--mock / --real）
├── case_manifest.json      # 用例清单（case_id 集合 == testcases CSV，全量）
├── testcases/              # 黑盒用例 CSV（L0=8 / L1=501 / L2=6，由 1.4 测试设计生成）
├── design/                 # 测试设计中间件（03 参数 / 05 约束 / 07 因子值 …）
└── results/
    ├── st_dev_result.json  # 开发期执行结果（Mock CPU golden，全 case passed）
    └── st_dev_run.log      # 执行日志（含每条 case_id）
```

## 运行

```bash
# Mock 模式：CPU golden 自测（route=st_cpp，无需 NPU；本开发任务证据来源）
bash run.sh --mock

# Real 模式：GE 图模式 NPU 执行（route=st_real，需 NPU + 已安装 custom_opp 自定义算子包）
bash run.sh
```

## Mock 模式（route=st_cpp）说明

逐条读取 `testcases/*.csv`，对每条用例：

- **功能用例（L0/L1）**：按值域均匀采样并按 dtype 量化生成 var/m/v/grad + 6 标量；
  - golden = `spec.math_semantics.formula`（form A，double 内部）→ 量化回 dtype；
  - device-twin = 代数等价 form B（double 内部）→ 量化回 dtype；二者对拍（交叉验证公式/量化/比对管线）；
  - 同时计算 **FP32 内部精度诊断**（form A，float 内部 vs golden），模拟 arch22 kernel 内部 FP32 计算误差（信息项）；
  - 精度判据 MERE < rtol 且 MARE < 10×rtol，rtol 直接取自 `spec.numerical_tolerance.per_dtype`
    （fp32=1.22e-4 / fp16=9.77e-4 / bf16=7.81e-3）；
  - 大 shape 取代表性子集（≤4096 elem，逐元素独立计算等价）；空 tensor 入空出空（returns_empty）；
  - determinism：重复执行逐位（bitwise）一致校验（`spec.determinism`）。
- **异常用例（L2）**：模拟 host 侧 CheckDtype/CheckShape/null/rank 校验，正确拒绝即通过
  （映射 `spec.error_codes`：null_input / shape_mismatch / dtype_not_supported）。
- **spec 补充覆盖**（非 manifest 计数，强化证据）：rank0 标量张量、rank8 上限、grad 全 0、
  grad 含 NaN 传播、form A vs form B 一致性 —— 对应 `TEST.md` §6/§7 设计声明的显式补充。

## golden 公式（唯一判据，已修正 golden.py:69 `v_hat` 笔误）

```
lr_t = lr * sqrt(1 - beta2_power) / (1 - beta1_power)
m_new = m + (1 - beta1) * (grad - m)              # == beta1*m + (1-beta1)*grad
v_new = v + (1 - beta2) * (grad*grad - v)         # == beta2*v + (1-beta2)*grad*grad
numerator = use_nesterov ? (m_new*beta1 + (1-beta1)*grad) : m_new
var_new = var - lr_t * numerator / (epsilon + sqrt(v_new))   # 两分支分母均用更新后 v_new
```

bf16/fp16 先升 FP32 计算后转回（与 arch35/arch22 kernel 内部 FP32 一致）。
