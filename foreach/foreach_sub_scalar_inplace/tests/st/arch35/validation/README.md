# ForeachSubScalarInplace aclnn 校验用例（TTK）

本目录用例针对手写 aclnn 接口 `aclnnForeachSubScalarInplace`
（`op_host/op_api/aclnn_foreach_sub_scalar_inplace.cpp`）的入口校验。

## 正向用例

`../ttk_aclnn_foreach_sub_scalar_inplace_st.csv`，14 条，覆盖所有**通过分支**：

| 校验 | 用例 |
|---|---|
| dtype 支持 {f32,f16,bf16,i32} | `sub_f32_n1` / `sub_f16_scalar_f16_n2` / `sub_bf16_scalar_f32_n2` / `sub_i32_scalar_i32_n2` |
| scalar dtype 矩阵（f32→f32；f16→f16/f32；i32→i32；bf16→f32） | 上述 + `sub_f16_scalar_f32_n2` |
| x 逐元素 dtype 一致 | 全部正向 |
| format 非 private | 全部正向（ND） |
| x / scalar 的 MAX_DIM=8 | `sub_f32_rank8` / `sub_f32_scalar_rank0` / `sub_f32_scalar_2d` |
| scalar shapeSize == 1 | `sub_f32_scalar_rank0` / `sub_f32_scalar_2d` |
| 非连续 x / scalar | `sub_f16_noncontig_x` / `sub_f32_noncontig_x_n2` / `sub_bf16_noncontig_scalar` / `sub_f32_noncontig_mixed` |
| list_len 上界 256 | `sub_i32_n256` |

golden 使用 `tests/assets/golden.py` 中已注册的 `ForeachSubScalarInplaceAclnnSpec`，
无需额外 `--plugin` 文件；CI 以 `--plugin <op>/tests` 加载。

```bash
python3 -m ttk aclnn -i ttk_aclnn_foreach_sub_scalar_inplace_st.csv \
  --plugin ../../tests
```

## 反向用例

`validation/aclnn_foreach_sub_scalar_inplace_negative.csv`，12 条，逐条触发
`ACLNN_ERR_PARAM_NULLPTR` / `ACLNN_ERR_PARAM_INVALID`（nullptr、dtype、scalar
dtype 非法组合、scalar shapeSize、rank=9、private format）。每行的
`expected_error` 列记录期望错误码，TTK 会忽略该列。

> TTK 的 aclnn 用例没有 expected-error 机制：反向用例在设备上执行时正确结果就是
> `ACLNN_EXECUTE_FAILED`（TTK 记为 FAIL），请按 `expected_error` 对照日志中的
> `Acl API Call aclnnForeachSubScalarInplaceGetWorkspaceSize() Failed: ...`。
> 若要自动判定错误码，应补 `tests/ut/op_host/op_api/` 的 C++ UT。

TTK 无法表达、故未列入的校验：空 TensorList（`x->Size()==0`，嵌套 shape 不能
表达长度为 0 的列表）；list_len > 256（由 tiling 校验）。
