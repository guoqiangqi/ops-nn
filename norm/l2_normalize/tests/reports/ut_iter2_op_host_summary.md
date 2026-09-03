# L2Normalize 迭代二 UT 执行报告（A2 轨道：全分支 + infershape，无回归）

| 项目 | 内容 |
|------|------|
| 日期 | 2026-09-03 |
| 迭代 | 2（PLAN.md `iterations[2].wave2.a2`：全 TilingKey 分支 UT + infershape UT） |
| 验收标准 | 全分支 UT 覆盖且无回归（迭代一 47+1 条全绿 + 新增全分支/infershape 用例全绿） |
| 运行环境 | **x86 host 侧 gtest**（无 NPU；host tiling/infershape 纯逻辑不需要 NPU。实机 Ascend950PR_9579 仍处 NPU Alarm，与 UT 无关） |
| 构建环境 | CANN 9.2.0（`source /workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0/set_env.sh`） |
| 构建命令 | `bash build.sh -u --ophost --ops=l2_normalize --soc=ascend950 -j16`（覆盖率加 `--cov`） |
| 测试目标 | `nn_op_host_ut`（构建后自动执行；另以直跑复跑取证） |
| 用例文件 | `tests/ut/op_host/arch35/test_l2_normalize_tiling.cpp`（原地扩展）、`tests/ut/op_host/test_l2_normalize_infershape.cpp`（新增） |
| 原始日志 | `tests/reports/ut_iter2_op_host_full_branch_gtest.log` |

## 结果

**状态：✅ 通过（72/72，无回归）**

| 验证项 | 结果 | 详情 |
|-------|------|------|
| 编译 | 通过 | tiling + infershape 两个 UT 模块合入 `nn_op_host_ut`，链接成功 |
| 迭代一无回归 | 通过 | 既有 48 条（47 + 12032 守卫）全部原样通过，0 修改 0 失败 |
| 全分支 UT（新增 18 条 tiling） | 通过 | MULTI_SEG 14 + 布局守卫 1 + ARA 深度 3 + AR_SPLIT_D dtype 对 1 |
| infershape UT（新增 6 条） | 通过 | shape/range/dtype 一进一出传播全绿 |
| 行覆盖率（op_host/arch35/l2_normalize_tiling.cpp） | **99.7%** | 368/369 行（gcov/lcov tracefile 口径） |
| 函数覆盖率（同上） | **100.0%** | 21/21 函数 |
| 行覆盖率（op_host/l2_normalize_infershape.cpp） | **90.0%** | 18/20 行 |
| 函数覆盖率（同上） | **100.0%** | 3/3 函数 |

> 覆盖率取数：`bash build.sh -u --ophost --ops=l2_normalize --soc=ascend950 --cov -j16`，
> tracefile `build/tests/ut/cov_report/cpp_utest/ops.info`（LH/LF、FNH/FNF 原始数据），
> genhtml 渲染于 `build/tests/ut/cov_report/cpp_utest/`。
> 未覆盖 3 行均为防御性分支，非可表达路径：
> ① tiling :309（ARA tmpBuf 复核 `rUb--`）——需 `rChunk×alignedCols > 65536` 元素且仍入预算，
>    248KB UB 下逐元素预算把乘积上限压在 ~2 万，数学不可达（DESIGN §3.4「复核通常一次通过」留痕），为其他 UB 容量档位兜底；
> ②③ infershape :59-60（x shape range 未设置的早退分支）——faker 始终物化 min/max tensor，无法构造 GetMin()==nullptr。

## 用例清单（72 条 = 48 既有 + 24 新增）

### 既有 48 条（零改动回归）
迭代一 47 条（合轴 9 / 判定表 10 / AR_FULLLOAD 11 / AR_SPLIT_D 1 / ARA 2 / ELEWISE 3 / 拒绝 6 / eps 5 / TilingParse 1）+ 迭代二 A1 新增 12032 窄带守卫 1 条 —— 全部通过。

### 新增 tiling 18 条（按任务 4 项重点分组）

**① MULTI_SEG 新 TilingData 字段深度断言（accStrides 32B 填充布局 / alignedAcc / endsWithA / dimCount / accTotal）**
- `mseg_bc4_alignment_trigger_ar_inner`：spec boundary case 4 `[2,3,4]×[0,2]`（issue 对齐触发 case）：A[1] 前置、dimCount=4、endsWithA=0、accTotal=3/alignedAcc=8（CeilAlign(3,8)）、ubFactorN=3/chunkCols=4；fp16/fp32 全结构 memcmp 相等
- `mseg_ar_inner_params`：`[2,3,4,5]×[1,3]` AR 内段全字段（strides/accStrides[2]=1 占位/双核分组）
- `mseg_rleading_a1_prepend`：R 开头前置 A[1]（[1,2,3,4,5] 序列、strides=[120,60,20,5,1]、accStrides[2]=8/accStrides[4]=1、alignedAcc=24）
- `mseg_accstrides_padded_layout_nested`：嵌套填充布局 alignedAcc=40（5 块×8 槽）+ **fp32/fp16 alignedCols 8 vs 16 dtype 分档**
- `mseg_rank8_dimcount9_cap`：rank-8 × 4 R 段 → dimCount=9 触顶 COLLAPSE_CAP；accStrides=[72,24,8] 全 8 倍数（递归 32B 不变量）
- `mseg_group_split_multicore`：groupCount=100 > 64 核 → blockFactor=2/usedCoreNum=50/tailCoreTiles=2

**② MULTI_SEG UB 成本模型求解路径（预算内 + 极大性/整链路断言）**
- `mseg_ar_inner_budget_shrink_dtype_pair`：innerCols=100000 → 列折半链 781（fp32）/1562（fp16），行批 8；预算内 + 上一档越界双断言
- `mseg_ar_inner_rows_aligndown_to_8`：rowsFull=20 直接可容 → issue 对策 2 的 AlignDown(.,8)=16
- `mseg_ar_inner_row_decrement`：rowsFull=1000 放不下 → 行批递减到预算边再收敛 8（覆盖 rowsB-- 分支）
- `mseg_ara_inner_tile_shrink_dtype_pair`：tileA0Len 折半 1536（fp32）vs 3072（fp16）、rChunkMax=3、accStrides[2]=3072
- `mseg_ara_rchunk_decrement_dtype_pair`：rChunkMax=185（fp32，预算极大性 185✓/186✗）vs 255（fp16 repeat 上限）

**③ 分支隔离 / 结构守卫 / eps**
- `mseg_family_fields_isolated_across_branches`：AR/ARA/EMPTY 路径 MULTI_SEG 族字段全零；MULTI_SEG 路径单段族字段全零（确定性复位，GET_TILING_DATA_WITH_STRUCT memcpy 配对语义看护）
- `tilingdata_multiseg_fields_appended_after_legacy`：offsetof 守卫（新字段追加在 rChunk/alignedAcc 之后，迭代一全结构 memcmp 语义不扰动）
- `mseg_eps_zero_passthrough`：MULTI_SEG 路径 eps=0 原样透传（spec boundary eps=0）

**④ ARA/AR_SPLIT_D dtype 泛化深度用例（fp16/fp32 双 binary 路径参数差异显式断言）**
- `ara_aligned_cols_dtype_divergence`：a0Size=20 → alignedCols 24（fp32 8 元素块）vs 32（fp16 16 元素块）
- `ara_tile_cols_ub_cap_dtype_pair`：tileA0Len UB 列上限 10064（fp32）vs 15104（fp16），a0Outer=2、rChunkMax=1（列上限处单行批）
- `ara_rchunkmax_two_step_formula_dtype_pair`：DESIGN §3.10 数值示例复现——fp32 R_ub=188（UB 界先于 repeat 255 咬合）vs fp16 R_ub=314（repeat 255 咬合）；独立两步公式复算交叉校验
- `splitd_params_dtype_pair`：rSize=32768 → chunkCols 12080/numChunks=3/last=8608（fp32）vs 20128/2/12640（fp16）

### 新增 infershape 6 条（PLAN 迭代二 a2 scope：一进一出传播）
- `infershape_functions_registered`：infer_shape / infer_shape_range / infer_datatype 三注册非空
- `infershape_rank1_to_rank8_propagation`：rank 1→8 全档 y.shape==x.shape
- `infershape_dynamic_dim_minus1_propagation`：-1 动态维（首/中/尾/双动态/TEST.md dyn_* 形态）位置保持传播
- `infershape_range_propagation`：静态 range min/max 逐维传播
- `infershape_range_dynamic_dims_propagation`：动态维 range（TEST.md dyn 典型形态 [(1,200)]×…）
- `infershape_dtype_passthrough`：fp16/fp32 dtype 透传（same_as_first_input）

## 覆盖分支小结（相对迭代一增量）

| 迭代一覆盖 | 迭代二补齐 |
|-----------|-----------|
| 判定表 7 级关键路径（每级 1-3 条路由断言） | MULTI_SEG 全字段深度（Step 1 序列归一 / Step 2 accStrides 填充布局 / Step 3 AR+ARA 双形态 UB 求解全部路径：列折半、行递减、AlignDown、rChunk 递减 / Step 4 分组切分多核） |
| ARA 全载/分载形态参数（rChunk 留痕） | dtype 感知 alignedCols 分档、tileA0Len UB 上限、两步公式数值示例、cross-check 独立复算 |
| AR_SPLIT_D 单 dtype 标定 | fp16/fp32 chunkCols 对比断言 |
| — | infershape 三函数（shape/range/dtype）全绿 |
| TilingData 常规字段 | MULTI_SEG 族字段追加布局守卫 + 跨分支确定性复位隔离 |

## 验收核对

- [x] 全 TilingKey 分支 UT：6 个 TilingKey（EMPTY/ELEWISE/AR_FULLLOAD/AR_SPLIT_D/ARA_STRIDED/MULTI_SEG）全部有参数级深度用例（判定表路由 + 各模板参数推导 + dtype 对）
- [x] infershape UT：shape（rank 1-8 + 动态维）/ shape range / dtype 三类传播
- [x] 无回归：迭代一 47+1 条全绿（文件零改动，仅追加）
- [x] 覆盖率：tiling 99.7% 行 / 100% 函数；infershape 90% 行 / 100% 函数（均 ≥ 80% 门槛；未覆盖 3 行为 faker/数学不可达防御分支，已在上方留痕）
- [x] 机器证据：gtest 日志（`ut_iter2_op_host_full_branch_gtest.log`）+ lcov tracefile（`ops.info`）+ genhtml 报告
