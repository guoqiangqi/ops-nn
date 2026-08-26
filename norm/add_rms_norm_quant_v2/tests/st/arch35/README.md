# AddRmsNormQuantV2 Ascend 950 ACLNN 补充测试

`ttk_aclnn_add_rms_norm_quant_v2_shape_contract.csv` 是现有 500 条 ACLNN
用例的正交补充集，不替代已有的 dtype、可选输入和常用网络 shape 用例。

现有 500 条用例的 `gamma` 均为一维 `[N]`，`x` 仅覆盖 1 至 3 维，且
`xOut`、`rmsNormOut` 始终同时存在，因此无法覆盖 ACLNN V2 的二维参数
预处理和可选输出契约。本补充集覆盖：

- `x` 的 1 至 8 维，以及 `gamma` 的 1 至 7 维合法尾轴组合；
- 历史兼容别名 `gamma/beta=[1,N]`；
- `gamma` 与 `x` 同形状、合法多尾轴 gamma、含 singleton 的多尾轴 gamma；
- 950 上 `xOut+rmsNormOut` 双输出的 `outputRes` 计算路径；
- `scales2/zeroPoints2` 均为空、仅 `zeroPoints2` 存在等可选输入组合；
- INT8、HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN 四种量化输出。

非法 gamma shape、缺少 950 必选 `xOut`、非法 dtype tuple 等拒绝路径由
`tests/ut/op_host/op_api/test_aclnn_add_rms_norm_quant_v2.cpp` 覆盖，避免把
“预期拒绝”混入 TTK 精度 PASS 统计。

`rmsNormOut` 为空的可选输出路径也由上述 op_api UT 覆盖。TTK 3.0 会把
合法的可选输出缺省记作 `NO_OUTPUT` 并将整条用例判为 FAIL，因此本 CSV
统一申请 `rmsNormOut`，保证它可以直接作为精度门禁运行。

在已部署待测算子包并加载 TTK golden 插件后执行：

```bash
python3 -m ttk aclnn \
  -i norm/add_rms_norm_quant_v2/tests/st/arch35/ttk_aclnn_add_rms_norm_quant_v2_shape_contract.csv \
  --pc=1 --plugin /path/to/ops-test-kit/ttk/user_defined_modules
```
