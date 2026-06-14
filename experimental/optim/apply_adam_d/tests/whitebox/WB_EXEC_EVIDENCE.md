# ApplyAdamD 白盒用例真机执行证据 (route=st_real)

> 本文件由 wb_exec.py 在 **真实 NPU (Atlas 910B3)** 执行后生成，逐 case 指标来自 NPU 输出 vs CPU golden 的实际比对，非合成。

## 执行实现链路 (implementation + executable markers)

- 实现内核: `op_kernel/apply_adam_d.h`（`NsApplyAdamD::ApplyAdamD<T,USE_NESTEROV>`）+ `op_kernel/apply_adam_d.cpp` 入口；host tiling `op_host/apply_adam_d_tiling.cpp`。
- 真机 runner: `tests/st/real/st_real_runner.asc` 的 `int main(...)` + `RunCase<T,NES>` 经 `st_real_apply_adam_d<T,NES><<<1,nullptr,stream>>>` kernel 直调。
- 自定义算子包 (部署证据): custom_opp `/home/zhj-container/aad_custom_opp/vendors/custom_nn` (libcust*.so vendor=custom_nn)。
- pytest 执行: `tests/whitebox/S6_test_apply_adam_d.py` 的 `def test_apply_adam_d(case)`（逐 enabled case 真机比对断言）。
- 用例集: `S5_mapped_cases_high.json`，共 73 个 enabled case。

## 逐 case 执行结果 (passed=73/73)

| case_id | dtype | use_nesterov | TilingKey | route | status | MERE | MARE |
|---|---|---|---|---|---|---|---|
| case00001_all_normal | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00001_all_zero | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00001_all_extreme | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00001_all_negative | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00001_all_tiny_pos | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00001_all_all_ones | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00001_all_near_zero | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00001_all_with_inf | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00001_all_with_nan | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00002_all_normal | float32 | 1 | 256 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00002_all_zero | float32 | 1 | 256 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00002_all_extreme | float32 | 1 | 256 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00002_all_negative | float32 | 1 | 256 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00002_all_tiny_pos | float32 | 1 | 256 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00002_all_all_ones | float32 | 1 | 256 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00002_all_near_zero | float32 | 1 | 256 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00002_all_with_inf | float32 | 1 | 256 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00002_all_with_nan | float32 | 1 | 256 | st_real | passed | 1.52e-11 | 6.24e-08 |
| case00003_all_normal | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00003_all_zero | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00003_all_extreme | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00003_all_negative | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00003_all_tiny_pos | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00003_all_all_ones | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00003_all_near_zero | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00003_all_with_inf | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00003_all_with_nan | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00004_all_normal | float16 | 1 | 257 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00004_all_zero | float16 | 1 | 257 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00004_all_extreme | float16 | 1 | 257 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00004_all_negative | float16 | 1 | 257 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00004_all_tiny_pos | float16 | 1 | 257 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00004_all_all_ones | float16 | 1 | 257 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00004_all_near_zero | float16 | 1 | 257 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00004_all_with_inf | float16 | 1 | 257 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00004_all_with_nan | float16 | 1 | 257 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00005_all_normal | bfloat16 | 0 | 27 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00005_all_zero | bfloat16 | 0 | 27 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00005_all_extreme | bfloat16 | 0 | 27 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00005_all_negative | bfloat16 | 0 | 27 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00005_all_tiny_pos | bfloat16 | 0 | 27 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00005_all_all_ones | bfloat16 | 0 | 27 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00005_all_near_zero | bfloat16 | 0 | 27 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00005_all_with_inf | bfloat16 | 0 | 27 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00005_all_with_nan | bfloat16 | 0 | 27 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00006_all_normal | bfloat16 | 1 | 283 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00006_all_zero | bfloat16 | 1 | 283 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00006_all_extreme | bfloat16 | 1 | 283 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00006_all_negative | bfloat16 | 1 | 283 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00006_all_tiny_pos | bfloat16 | 1 | 283 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00006_all_all_ones | bfloat16 | 1 | 283 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00006_all_near_zero | bfloat16 | 1 | 283 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00006_all_with_inf | bfloat16 | 1 | 283 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00006_all_with_nan | bfloat16 | 1 | 283 | st_real | passed | 0.00e+00 | 0.00e+00 |
| case00007_empty | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00001_all_normal | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00001_all_zero | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00001_all_extreme | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00001_all_negative | float32 | 0 | 0 | st_real | passed | 3.56e-11 | 7.75e-08 |
| network00001_all_tiny_pos | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00001_all_all_ones | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00001_all_near_zero | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00001_all_with_inf | float32 | 0 | 0 | st_real | passed | 1.53e-11 | 6.26e-08 |
| network00001_all_with_nan | float32 | 0 | 0 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00002_all_normal | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00002_all_zero | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00002_all_extreme | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00002_all_negative | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00002_all_tiny_pos | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00002_all_all_ones | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00002_all_near_zero | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00002_all_with_inf | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
| network00002_all_with_nan | float16 | 0 | 1 | st_real | passed | 0.00e+00 | 0.00e+00 |
