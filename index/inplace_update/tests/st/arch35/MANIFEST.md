# InplaceUpdate TTK 用例资产 MANIFEST（tests/st/arch35）

本目录存放 InplaceUpdate 算子的 TTK 测试用例资产（Kernel/GEIR 通路共用 Kernel 形态 CSV，26 列标准表头）。

## 文件清单

| 文件 | 用例数 | 类型 | 说明 |
|------|--------|------|------|
| `ttk_kernel_inplace_update_st.csv` | 100 | 看护集（正向+受控拒绝见证） | Kernel 通路看护集（L0 因子网格代表+L1 分层+L2 逐类代表），执行模式 `ttk kernel` |
| `ttk_geir_inplace_update_st.csv` | 27 | 看护集（GEIR 投影） | GE 图通路留证子集，执行模式 `ttk geir` |
| `supplement_kernel.csv` | 34 | 防复发+边界受控补充 | 6 条校验类拒绝用例（L2）+ 28 条索引边界正向用例（bnd），执行模式 `ttk kernel` |

配套 golden 资产位于 `../assets/`：`golden.py`（TestSpec，含 third_party 声明与 tolerance）与 `golden_invariant_check.py`（golden 不变量自检脚本）。

## supplement_kernel.csv 构成

### 存量校验类（6 条，`l2_` 前缀，预期全部被拒绝）

| 用例 | 构造 | 预期拒绝形态 | 关联 Issue |
|------|------|--------------|-----------|
| `l2_indices_2d` | indices 二维 | OPTILING_FAILURE（tiling 一维校验） | #7593 |
| `l2_v_rank0_scalar` | v rank=0 | OPTILING_FAILURE（v.shape[0]==K 校验） | #7592 |
| `l2_x_dim0_over_int32max` | x.shape[0]=2^31 | OPTILING_FAILURE（维值域校验） | #7594 |
| `l2_inner_size_overflow_empty` | 空 tensor 尾维连乘溢出 int64 | INPUT_GEN_FAILURE（tiling 先拒） | #7596 |
| `l2_x_rank9_over_limit` | x 9-D | OPTILING_FAILURE（rank≤8 上界） | #7626 |
| `l2_x_dtype_bf16` | x/v bfloat16 | BINARY_MATCH_FAILURE（dtype 不在预编译 binary 键集） | #7626 |

### 索引边界受控用例（28 条，`bnd_` 前缀，fp16/fp32 双 dtype，预期全部 PASS，binary_equal 逐位）

算子公开语义：越界（含负数）索引静默跳过；重复索引最后一次写入胜出（last-wins）。存量用例的 indices 值域全为 `(0, n-1)` 合法随机，以下用例以 CSV `attributes` 列钉死索引张量值（TTK 张量值指定形态）补齐边界覆盖：

| 构造族 | indices 值（n=6） | 语义见证 |
|--------|-------------------|----------|
| `bnd_dup_adjacent_{f16,f32}` | `[1, 1]` | 相邻重复，y[1] 取 v 末次行 |
| `bnd_dup_gap_{f16,f32}` | `[1, 2, 1]` | 间隔重复，y[1] 取 v[2] |
| `bnd_dup_cross_{f16,f32}` | `[2, 1, 2]` | 交叉重复，y[2] 取 v[2]、y[1] 取 v[1] |
| `bnd_dup_all_same_{f16,f32}` | `[0, 0, 0, 0]` | 全同重复，y[0] 取 v[3] |
| `bnd_dup_lastwins_k8_{f16,f32}` | `[0,1,5,5,5,2,3,5]`，v 钉死行 111/222/333 | 大 K 显式 last-wins，终值 y[5]=333 行 |
| `bnd_oob_full_{f16,f32}` | `[7, 8]`（n+1, n+2） | 全越界静默跳过，y == x |
| `bnd_oob_upper_mix_{f16,f32}` | `[5, 6]`（n-1, n） | 上界边界混合，y[5]=v[0] 且 6 跳过 |
| `bnd_oob_int32max_{f16,f32}` | `[2147483647]` | INT32_MAX 越界静默跳过，y == x |
| `bnd_neg_single_{f16,f32}` | `[-1]` | 负数索引静默跳过，y == x |
| `bnd_neg_double_{f16,f32}` | `[-2]` | 非边界负值静默跳过，y == x |
| `bnd_neg_int32min_{f16,f32}` | `[-2147483648]` | INT32_MIN 越界静默跳过，y == x |
| `bnd_neg_mixed_{f16,f32}` | `[-1, 0, -7, 2]` | 负数+合法混合，y[0]=v[1]、y[2]=v[3] |
| `bnd_cross_dup_oob_{f16,f32}` | `[1, 1, 9]` | 重复+越界交叉，y[1]=v[1] |
| `bnd_cross_dup_neg_{f16,f32}` | `[-1, -1, 2]` | 重复+负数交叉，y[2]=v[2] |

关联 Issue：#7729（golden third_party 参考生态声明修正与索引边界用例补全）。

## 执行口径

```bash
cd <ops-test-kit>
python3 -m ttk kernel -i <本目录CSV> --plugin <算子>/tests/assets/golden.py \
  --pc=1 --task-prof=false --run 1 --warmup false -d false -b release --seed 42 \
  --no-memory-check --devices 0 -o <输出result.csv>
```

- golden 声明全 dtype `binary_equal`（纯数据搬运算子，逐位零容差），禁用 `--compare mixed`
- `l2_` 前缀用例预期被拒绝（退出码非 0 为正常形态，按用例级行为判定）
- `bnd_` 前缀用例预期全 PASS（golden 滤越界+last-wins 与 kernel 逐位一致）
