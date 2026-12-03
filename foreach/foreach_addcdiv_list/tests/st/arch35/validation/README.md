# ForeachAddcdivList aclnn 校验用例（TTK）

本目录用例针对手写 aclnn 接口 `aclnnForeachAddcdivList`
（`op_host/op_api/aclnn_foreach_addcdiv_list.cpp`）的入口校验。

## 正向用例

`../ttk_aclnn_foreach_addcdiv_list_st.csv`，15 条，覆盖所有**通过分支**：

| 校验 | 用例 |
|---|---|
| dtype 支持 {f32,f16,bf16} | `addcdiv_f32_n1` / `addcdiv_f16_n2` / `addcdiv_bf16_n3` |
| scalars dtype == x dtype | 同上（含 bf16 scalars） |
| x1/x2/x3/out 逐元素 dtype 一致 | 全部正向 |
| format 非 private | 全部正向（ND） |
| scalars shapeSize == list_len | `addcdiv_f32_scalars_rank0` / `addcdiv_f32_scalars_2d` |
| 逐元素 shapeSize 一致（形状可不同） | `addcdiv_f32_shape_size_only` |
| rank 0 / rank 8 | `addcdiv_f32_rank0` / `addcdiv_f32_rank8` |
| list_len 上界 256 | `addcdiv_f32_n256` |
| 非连续 x1/x2/x3/out | `addcdiv_f16_noncontig_all` / `addcdiv_bf16_noncontig_x2x3_n2` / `addcdiv_f32_noncontig_out` / `addcdiv_f32_noncontig_mixed_n2` |
| 非连续 scalars（Contiguous 分支） | `addcdiv_f32_noncontig_scalar_stride` / `addcdiv_f32_scalar_slice` |

golden 使用 `tests/assets/golden.py` 中已注册的 `ForeachAddcdivListAclnnSpec`，
无需额外 `--plugin` 文件；CI 以 `--plugin <op>/tests` 加载。

```bash
python3 -m ttk aclnn -i ttk_aclnn_foreach_addcdiv_list_st.csv \
  --plugin ../../tests
```

## 反向用例

`validation/aclnn_foreach_addcdiv_list_negative.csv`，19 条，逐条触发
`ACLNN_ERR_PARAM_NULLPTR` / `ACLNN_ERR_PARAM_INVALID`（nullptr、列表长度、
dtype、private format、shapeSize）。每行的 `expected_error` 列记录期望错误码，
TTK 会忽略该列。

> TTK 的 aclnn 用例没有 expected-error 机制：反向用例在设备上执行时正确结果就是
> `ACLNN_EXECUTE_FAILED`（TTK 记为 FAIL），请按 `expected_error` 对照日志中的
> `Acl API Call aclnnForeachAddcdivListGetWorkspaceSize() Failed: ...`。
> 若要自动判定错误码，应补 `tests/ut/op_host/op_api/` 的 C++ UT。

TTK 无法表达、故未列入的校验：空 TensorList（`x1->Size()==0`，嵌套 shape 不能
表达长度为 0 的列表）；list_len > 256（由 tiling 校验）。
