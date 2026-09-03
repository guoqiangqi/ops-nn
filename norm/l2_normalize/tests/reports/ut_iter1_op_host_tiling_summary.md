# L2Normalize 迭代一 UT 执行报告（A2 轨道：op_host tiling 核心路径）

| 项目 | 内容 |
|------|------|
| 日期 | 2026-09-03 |
| 迭代 | 1（PLAN.md wave2.a2：核心路径 UT） |
| 验收标准 | tiling 判定与主线路径 UT 通过 |
| 运行环境 | **x86 host 侧 gtest**（无 NPU；host tiling 纯逻辑不需要 NPU） |
| 构建环境 | CANN 9.2.0（`source /workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0/set_env.sh`） |
| 构建命令 | `bash build.sh -u --ophost --ops=l2_normalize --soc=ascend950 -j16` |
| 测试目标 | `nn_op_host_ut`（构建后自动执行） |
| 用例文件 | `tests/ut/op_host/arch35/test_l2_normalize_tiling.cpp` |
| 原始日志 | `tests/reports/ut_iter1_op_host_tiling_gtest.log` |

## 结果

**状态：✅ 通过**

| 验证项 | 结果 | 详情 |
|-------|------|------|
| 编译 | 通过 | UT 目标 `nn_op_host_ut` 链接成功，无告警级错误 |
| 用例执行 | 通过 | 47/47，0 失败（7 ms） |
| 行覆盖率（l2_normalize_tiling.cpp） | 100.0% | 307/307 行（gcov, genhtml 报告） |
| 函数覆盖率（l2_normalize_tiling.cpp） | 100.0% | 19/19 函数 |

> 覆盖率取数：`bash build.sh -u --ophost --ops=l2_normalize --soc=ascend950 --cov -j16`，
> 报告落点 `build/tests/ut/cov_report/cpp_utest/norm/l2_normalize/op_host/arch35/l2_normalize_tiling.cpp.gcov.html`。
> 注：本机 lcov 2.0-1 的 `--list` CLI 显示列异常（显示 6.3%），以 tracefile 原始数据
> （`LH:307/LF:307`、`FNH:19/FNF:19`）与 genhtml 渲染（100.0%）为准。

## 用例清单（47 条，按任务 5 项重点分组）

### 1. tiling 合轴（CollapseDims，经 ReductionTilingData 字段断言，9 条）
- `collapse_negative_axis_equivalent`：负轴转正（[-1] ≡ [2]，全 struct memcmp 相等）
- `collapse_size1_adim_eliminated_rdim_kept`：[2,1,3] axis=[1] → A(2),R(1),A(3)（R 保留消歧，ARA rChunk=1）
- `collapse_leading_size1_adim`：[1,5,1,7] axis=[2] → A(5),R(1),A(7)
- `collapse_adjacent_rdims_merged`：[2,3,4] axis=[1,2] → A(2),R(12)（相邻 R 合并 → AR）
- `collapse_adjacent_leading_rdims_merged`：[2,3,4] axis=[0,1] → R(6),A(4)（→ ARA）
- `collapse_two_r_segments`：[2,3,4,5] axis=[1,3] → segCount=2、strides=[60,20,5,1]
- `collapse_duplicate_axis_dedup`：[1,1]/[-1,1] 去重等价
- `collapse_all_axes_reduce`：全轴归约退化 [R(6)] 单核
- `collapse_rank8_tail_axis`：rank-8 上界，7 个 A 维合并 A(128)

### 2. TilingKey 判定表 7 级优先级（10 条）
- 优先级 1（EMPTY）：`tilingkey_priority1_empty_tensor` / `..._beats_empty_axis`（1>2）/ `..._middle_zero_dim`
- 优先级 2（ELEWISE）：`tilingkey_priority2_elewise_when_axis_empty`
- 优先级 3（AR_FULLLOAD）：`tilingkey_priority3_ar_fullload`
- 优先级 4（AR_SPLIT_D）：`tilingkey_priority4_ar_split_d`
- 优先级 5（ARA 全载）：`tilingkey_priority5_ara_fullload_form`（rChunk==rSize 留痕）
- 优先级 6（ARA 分载）：`tilingkey_priority6_ara_rowsplit_form`（rChunk=255<300，repeat 上限）
- 优先级 7（MULTI_SEG）：`tilingkey_priority7_multi_seg`
- dtype 不进 key：`tilingkey_dtype_not_in_key`（fp16/fp32 同 key）
- TilingKey 期望值一律经 `GET_TPL_TILING_KEY(partition, mode)` 按算子自身 DECL 计算，不写死字面量

### 3. 越界/非法拒绝（6 条）
- `reject_invalid_dtype`（dtype_not_supported）
- `reject_output_dtype_mismatch`（x/y dtype 一进一出）
- `reject_rank_zero` / `reject_rank_nine`（shape_mismatch，rank∉[1,8]）
- `reject_axis_out_of_range`（attribute_value_out_of_range，正/负/混合列表）
- `accept_axis_boundaries`（-rank 与 rank-1 恰好合法）

### 4. eps 不做值域校验（5 条）
- `eps_zero/negative/large_accepted_and_passed_through`、`eps_nan_accepted_bit_exact`（按位相等）、
  `eps_passthrough_on_elewise_path`——均 SUCCESS 且 TilingData.eps 逐位透传

### 5. AR_FULLLOAD 主线路径参数推导（8 条）+ 支撑路径（7 条）
- `arfullload_params_fp32_r768`：colsAlign2VL=768、ubFactorN=15、numChunks=1、多核 2/64/2、blockDim=64
- `arfullload_params_fp32_r1024`：ubFactorN=11（= DESIGN §3.10 数值演算示例）
- `arfullload_params_fp32_r4096`：ubFactorN=2、行数<核数 → blockDim=8
- `arfullload_params_fp16_r1024/r4096`：ubFactorN=19/4（fp16 队列减半 → 行预算增大）
- `arfullload_colsalign_pads_to_2vl`：rSize=100 → colsAlign2VL=128
- `arfullload_reduce_axis_size1_tail`：[2,3,1] axis=[2] → rSize=1 走 AR
- `arfullload_threshold_boundary_fit/overflow`：fp32+UB248KB 边界 R=11904（FULLLOAD, U=1）/ R=12288（SPLIT_D）
- 每条 FULLLOAD 用例同时用 **DESIGN §3.10 不等式的独立复刻**（`ArFullLoadBytesDesign`）断言
  「预算内（fits）」与「极大（U+1 越界）」
- 支撑：`splitd_params`（chunkCols=12080/numChunks=2/lastChunkSize=4304）、
  `ara_params_fullload_form`、`ara_params_size1_rdim`、
  `elewise_params_small/multicore/fp16_ubformer`、`tiling_parse_fills_compile_info_from_platform`
- 全部成功路径断言 `workspace == 0`（DESIGN §3.4 Step 6）

## 遗留与说明

1. **kernel 侧数值逻辑不在本轮 UT 范围**：按任务说明，kernel 需 NPU/仿真；数值正确性已由迭代零
   穿刺（cannsim 4 组全过）验证，AR_FULLLOAD 等模板的设备侧回归在后续迭代上板。
2. **infershape UT 未包含**：迭代一 scope 为 tiling 判定 + 主线路径；infershape 用例按 PLAN 留待
   后续迭代（glob `test_*_infershape.cpp` 位置已就绪）。
3. **`ComputeReduceBufSize` 公式与 DESIGN §3.9 存在偏差**（代码 `CeilAlign(repeats,8)*8*4` vs
   设计/注释 `ceil(repeats/8)*8*4`；代码侧更保守=多预留），在窄边界带（U·B∈(8192,~12288]）导致
   路由与设计演算不同（如 fp32 R=12032@UB248KB：设计 FULLLOAD、实现 SPLIT_D）。方向安全
   （预留只多不少），不阻断本轮验收；详见
   `issues/issue_20260903_reduce-tmpbuf-formula_01.md`。
4. **lcov CLI 显示异常**：本机 lcov 2.0-1 `--list` 显示 6.3% 系显示 bug；tracefile 原始数据与
   genhtml HTML 均为 100.0%，已在覆盖率取证时双重核对。

## 复现步骤

```bash
cd /workspace/cannbot-debug/L2Normalize/ops-nn
source /workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0/set_env.sh
bash build.sh -u --ophost --ops=l2_normalize --soc=ascend950 -j16        # 编译 + 运行
bash build.sh -u --ophost --ops=l2_normalize --soc=ascend950 --cov -j16  # 覆盖率
```
