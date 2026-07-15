# DeepNormGrad Ascend 950 Test Results

Date: 2026-07-13

| Validation | Status | Evidence |
|---|---|---|
| Golden script self-test | PASS | `python3 tests/benchmark/deep_norm_grad_benchmark.py --self-test` -> `DeepNormGrad golden self-test: PASS` |
| Python syntax | PASS | `python3 -m py_compile tests/benchmark/deep_norm_grad_benchmark.py tests/assets/golden.py` |
| YAML and binary JSON parse | PASS | `spec.yaml` and `op_host/config/ascend950/deep_norm_grad_binary.json` parsed successfully |
| arch35 host UT | PASS | `build.sh -u --ophost --ops=deep_norm_grad --soc=ascend950`; 7/7 tests passed |
| arch35 code review | PASS | UB budget, uint64 offsets, queue allocation pairing, tail masks/padding, and disjoint stage writes checked |
| Ascend 950 opkernel build | PASS | FP32/FP16/BF16 release objects generated successfully |
| Clean package build | PASS | `build.sh --pkg --soc=ascend950 --ops=deep_norm_grad --vendor_name=custom --ccache=off -j8` |
| Package installation | PASS | Latest complete `.run` installed to `opp/vendors/custom_nn` at 11:00 |
| Source and binary freshness | PASS | Repo/deployed arch35 sources and build/deployed objects have matching MD5 values |
| aclnn device call | PASS | `test_aclnn_deep_norm_grad` exited 0; FP32 outputs matched NumPy golden |
| TTK CSV validation | PASS | 5/5 cases valid after selecting `/root/Ascend/cann-9.1.0` |
| TTK release-binary functional test | PASS | 5/5 cases, DYN and BIN four-output precision 100%, all OOB checks OK |
| Functional xlsx | PASS | `deep_norm_grad_arch35_function.xlsx` generated from the merged TTK result CSV |
| Full generalization | NOT_RUN | Current report covers low and critical paths only |
| Dedicated performance study | NOT_RUN | Observed TTK timings are not treated as a performance conclusion |
| Dedicated precision campaign | NOT_RUN | Functional golden comparison completed; no separate precision campaign was run |

## Release-Binary Cases

| Case | Coverage | DYN precision | BIN precision | BIN memory | Observed BIN time (us) |
|---|---|---|---|---|---:|
| `dng_fp32_unaligned_d1000` | FP32, non-aligned D=1000 | 4 outputs at 100% | 4 outputs at 100% | 5 checks OK | 5.066 |
| `dng_fp16_large_d65537` | FP16, D=65537, 17 D tiles | 4 outputs at 100% | 4 outputs at 100% | 5 checks OK | 36.436 |
| `dng_bf16_multidim_gamma` | BF16, gamma=(17,19), D=323 | 4 outputs at 100% | 4 outputs at 100% | 5 checks OK | 4.648 |
| `dng_fp32_small_d_many_rows` | FP32, N=4097, D=7, alpha=0 | 4 outputs at 100% | 4 outputs at 100% | 5 checks OK | 1026.021 |
| `dng_fp16_rank8_gamma7` | FP16, maximum supported ranks | 4 outputs at 100% | 4 outputs at 100% | 5 checks OK | 3.164 |

## Freshness Evidence

Source MD5 values are identical between the repository and deployed vendor tree:

```text
deep_norm_grad.cpp             340ac6885b4b6d33f4643ee24f95438d
deep_norm_grad.h               a44a60a8db2940b92720e5f03075e015
deep_norm_grad_tiling_data.h   53571c6cab74db64e4dedd6ff80b9a0c
```

Release object MD5 values are identical between `build/binary` and the deployed vendor tree:

```text
DeepNormGrad_01_high_performance.o   a9f30cb17ae8add1f60915aa0ba53006
DeepNormGrad_02_high_performance.o   e26ec15ccf025af4a810781edd1cb522
DeepNormGrad_03_high_performance.o   82944af26035d89aea70c96d3e2886f9
```

Raw functional evidence is stored in `deep_norm_grad_arch35_ttk_result.csv`. The xlsx is a functional report only;
no full-generalization, performance, or dedicated-precision completion is claimed.
