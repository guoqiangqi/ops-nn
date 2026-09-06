# GroupNormSiluQuant golden 标杆 —— 位置标记

golden 已随算子工程上库,**不在本目录重复拷贝**,仅标记仓上相对路径。

- **仓**:ops-nn
- **golden 相对路径**:`norm/group_norm_silu_quant/tests/assets/golden.py`
  - `__golden_group_norm_silu_quant(x, gamma, beta, quant_scale, **kwargs)` → `[y_i8, mean_out, rstd_out]`
  - 两遍法方差;per-tensor/per-channel quantScale;`clip(round(out/scale), -128, 127)`;bf16 位解码
- git 状态:已跟踪(`git ls-files` 命中)

> 标杆构造方法与三方精度验证见 `../05_test_result/precision/`(README + harness + xlsx)。
