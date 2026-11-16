# InplaceUpdate TTK 用例资产 MANIFEST（tests/st/arch35）

本目录存放 InplaceUpdate 算子的 TTK 测试用例资产（Kernel/GEIR 通路共用 Kernel 形态 CSV，26 列标准表头；TF 通路为 e2e 形态 17 列）。

## 文件清单

| 文件 | 用例数 | 类型 | 说明 |
|------|--------|------|------|
| `ttk_kernel_inplace_update_st.csv` | 85 | 看护集（正向+受控拒绝见证） | Kernel 通路看护集（L0 因子网格代表 44+L1 分层 35+L2 逐类代表 6），执行模式 `ttk kernel` |
| `ttk_geir_inplace_update_st.csv` | 27 | 看护集（GEIR 投影） | GE 图通路留证子集，执行模式 `ttk geir` |
| `ttk_tf_inplace_update_st.csv` | 20 | 看护集（TF e2e 投影） | TF 通路 e2e 看护子集（api_name=`tf.raw_ops.InplaceUpdate`，20 例全量），执行模式 `ttk e2e --provider tf` |
| `supplement_kernel.csv` | 28 | 防复发+边界受控补充 | 28 条索引边界正向用例（bnd），执行模式 `ttk kernel` |

配套 golden 资产位于 `../assets/`：`golden.py`（TestSpec，含 third_party 声明与 tolerance）与 `golden_invariant_check.py`（golden 不变量自检脚本）。

## supplement_kernel.csv 构成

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

校验类拒绝用例（原 6 条 `l2_` 前缀）已移除：同名拒绝语义由 HostUT 负向用例直调承载（`tests/ut/op_host/arch35/test_inplace_update_tiling.cpp` 与 `tests/ut/op_host/test_inplace_update_infershape.cpp`），移除映射见工作流侧 `ops/InplaceUpdate/checks/CODE_REVIEW_FIX.md`（T19.2 移除登记）。

## 执行口径

```bash
cd <ops-test-kit>
# kernel / supplement 路:
python3 -m ttk kernel -i <本目录CSV> --plugin <算子>/tests/assets/golden.py \
  --pc=1 --task-prof=false --run 1 --warmup false -d false -b release --seed 42 \
  --no-memory-check --devices 0 -o <输出result.csv>
# geir 路:
python3 -m ttk geir -i ttk_geir_inplace_update_st.csv -c -b=release \
  --plugin <算子>/tests/assets/golden.py --pc=1 --task-prof=false --run 1 \
  --warmup false --seed 42 --no-memory-check --devices 0 -o <输出result.csv>
# tf 路 (e2e):
python3 -m ttk e2e -i ttk_tf_inplace_update_st.csv --provider tf \
  --plugin <算子>/tests/assets/golden.py --pc=1 --task-prof=false --run 1 \
  --warmup false --seed 42 --no-memory-check --devices 0 -o <输出result.csv>
```

- golden 声明全 dtype `binary_equal`（纯数据搬运算子，逐位零容差），禁用 `--compare mixed`
- 看护集 `L2_exc_` 残留 6 行（missing×4=图链必选缺失域 + constraint_021/022）预期被拒绝（退出码非 0 为正常形态，按用例级行为判定），其余 dtype/constraint 类拒绝已迁 HostUT 承载
- `bnd_` 前缀用例预期全 PASS（golden 滤越界+last-wins 与 kernel 逐位一致）
- TF 件 20 例预期全 PASS（e2e TF 路历史 20/20 PASS 证据链在案）
