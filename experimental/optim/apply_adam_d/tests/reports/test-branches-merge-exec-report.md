# ApplyAdamD 用例汇合执行报告（黑盒 + 白盒）

> 范围：experimental/optim/apply_adam_d（ascend910b / DAV_2201）。
> 真值源：docs/spec.yaml（数学契约 / 精度阈值）。
> 运行环境：**NPU = Atlas 910B3**（kernel 直调 `<<<>>>` 真机执行真实 NsApplyAdamD 内核）+ host 侧负向校验（CPU）。
> 生成方式：黑盒结果取自 tests/st/results/st_real_result.json（已执行）；白盒结果取自本次 tests/whitebox 真机执行。

**状态**: ✅通过

## 1. 汇合执行汇总

| 用例分支 | 来源 | 用例数 | 通过 | 失败 | 通过率 | 运行环境 |
|---------|------|-------|------|------|-------|---------|
| 黑盒 ST（L0/L1/L2） | tests/st（CSV 驱动 + kernel 直调真机 / host 负向） | 515 | 515 | 0 | 100% | NPU 910B3 / CPU(负向) |
| 白盒（high enabled） | tests/whitebox（S5 high，kernel 直调真机） | 73 | 73 | 0 | 100% | NPU 910B3 |
| **汇合合计** | — | **588** | **588** | **0** | **100%** | NPU 910B3 |

白盒 low 档位（9 个全 normal base 用例）为 high 的基集，已被 high 的 `_all_normal` 变体覆盖，可经
`pytest --cases-file=S5_mapped_cases_low.json` 独立复跑。

## 2. 黑盒（515）分项

| 维度 | 明细 |
|------|------|
| 按 level | L0=8、L1=501、L2=6 |
| 按 route | st_real（功能用例真机执行）=509、st_cpp（L2 负向 host 拒绝校验）=6 |
| 判据 | spec.yaml numerical_tolerance.per_dtype（max_relative）：fp32=1.22e-4 / fp16=9.77e-4 / bf16=7.81e-3；NaN/Inf 结构一致 |
| 结果 | 515/515 passed（功能用例 max_rel 多为 0；负向用例正确检出 error_code） |

## 3. 白盒（73 enabled, high）分项

| 维度 | 明细 |
|------|------|
| 用例构成 | path 覆盖 6（每 TilingKey 1 条）× data_range 9 + network 2 × 9 + 空 tensor 1 = 73 |
| route | 全部 st_real（kernel 直调 `<<<>>>` 真实 NPU 910B3 执行真实 NsApplyAdamD 内核） |
| golden | numpy FP32-internal CPU oracle（逐步镜像 op_kernel/apply_adam_d.h；nesterov 分母用更新后 v_new） |
| data_range 覆盖 | normal / zero / extreme / negative / tiny_pos / all_ones / near_zero / with_inf / with_nan（9 形态全统一展开） |
| TilingKey 覆盖 | **6/6 = 100%**（0/1/27/256/257/283）；per_group nesterov_off / nesterov_on 各 100% |
| 分支覆盖 | FP32 no-cast / FP16,BF16 cast-up；use_nesterov 0/1；空 tensor 早退；tail-block + multi-loop |
| 结果 | 73/73 passed（达 spec 阈值；含 NaN/Inf 传播结构一致校验） |

## 4. 一致性核对

- 白盒 `results/st_result.json`（73）、`results/pytest_result.json`（73）、`results/pytest_collect.json`（73）三者 case_id 集合一致，全 passed，route∈{st_real}。
- `S6_tilingkey_coverage.json` 覆盖率 1.0，与 S2P2_param_def.json `tiling_keys`（6 键）期望集合一致，无未覆盖键。
- 黑盒 515 与白盒 73 同走 ascend910b 真实内核（同一 op_kernel/apply_adam_d.h，kernel 直调），路径口径一致，无回归。

## 5. 结论

黑盒（515）+ 白盒（73）汇合 **588 用例全部真实执行且 100% 通过**，6 TilingKey 全覆盖，
精度达 spec.yaml 阈值，无失败/跳过用例。**状态：✅通过**。
