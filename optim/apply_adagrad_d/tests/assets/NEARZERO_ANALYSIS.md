# ApplyAdagradD FP32 近零失败分析

## 结论

`apply_adagrad_d_nearzero_fixed` 是**确定性**近零用例，不是随机流导致：

- 输入：`var=1.0`、`accum=0.0`、`lr=1.0`、`grad∈(0.5,1.0)`（FP32，shape (8,)）。
- 数学参考：`var_new = 1 - 1*grad/sqrt(0+grad^2) = 1 - sign(grad) = 0`（grad>0），
  独立 FP64 参考精确为 **0.0**。
- 设备输出：**0.0**（全 8 个元素，seed=1 实测）。
- TF ApplyAdagrad golden（FP32）：部分元素为 **1.1920928955078125e-07**
  （1 ULP，计算顺序导致的 FP32 舍入），与设备的绝对差为 **1.1920929e-07**。
- 判据：
  - `--compare close`：**PASS**（100%，`isclose` 的 atol 覆盖 1 ULP）；
  - `--compare stat_rel_err`：**FAIL**，`mere=0.1875`、`mare=0.5`，
    threshold=`2^-13`。对精确 0/近零输出，相对误差定义不适用。

因此：**不是设备实现缺陷**；设备结果与 FP64 真值一致。问题落在
“FP32 golden 的 1 ULP 舍入 + stat_rel_err 在零点的适用性”，不是算子不支持。

## 复现

```bash
python3 -m ttk kernel \
  -i optim/apply_adagrad_d/tests/st/arch35/ttk_kernel_apply_adagrad_d.csv \
  -t apply_adagrad_d_nearzero_fixed \
  --plugin optim/apply_adagrad_d/tests \
  --compare stat_rel_err --run 1 --seed 1 \
  --task-prof false --no-memory-check
```

把 `--compare stat_rel_err` 换成 `--compare close` 即 PASS。仓库 CI 使用
`--compare close`，因此该用例可稳定通过。

## 为什么没有改用更宽松的判据

`stat_rel_err` 是当前 Spec 声明的标准。为了通过而改成 `mix_tolerance/close`
属于降低比较要求，本 PR 不做。该问题保留为**未解决问题**：需要精度规范层面
决定“精确零/近零输出是否在 stat_rel_err 中豁免”，或改用高精度 golden +
Promote 语义。本 PR 只保留确定性回归用例与上述归因。

## 历史对照（非本次修改引入）

此前同一 CSV 的 `ApplyAdagradD_ND_float32_IDZJZ4_000006` 在随机 seed 下也会
出现同类失败（新旧参考均会命中）；本次用固定 ranges 的确定性用例复现，
避免“挑 seed”争议。最坏点实测：golden=0.0、device=-1.1920928955078125e-07、
abs diff=2.384185791015625e-07（seed=3 的旧用例），同样为 1 ULP 量级。
