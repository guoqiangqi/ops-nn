# 2026-10-09（第二轮）gmsq 精度失败修复 + 业务 shape 全覆盖

承接首轮记录（同目录 2026-10-09_gmsq_python_precision_verify.md）。首轮脚本上板结果：
`uneven_groups`、`linear_beta_off`、`activate_right` 精度失败，其余 6 例
（example_small / single_expert / single_row / m_tail_baseM / wide_n_3072 /
business_decode_1024）通过。本轮：定位修复 + 补齐 5 个业务 shape + 失败诊断。

## 1. 根因分析（排除法 + 唯一全相关变量）

已逐项排查并排除的假设：

| 假设 | 排除依据 |
| --- | --- |
| beta/linear_beta/activate_left 属性未达 kernel | def 声明序=tiling 读取序=l0op OP_ATTR 序（beta,linear_beta,activate_left,group_list_type）；且 uneven_groups 全默认属性也失败，属性假设无法解释第三例 |
| stage-2 AIV 编号 / 行覆盖 | business_1024 通过 ⇒ GetBlockIdx 在 AIV 域覆盖全部 aivNum 核（否则 1024 行按 40 核×26 行必丢行）；M=32/37 的行切分算术逐行核对无遗漏 |
| AIV 数量与 usedCoreNum 失配 | 若 aivNum_reported > 实际 AIV 数，business(usedCoreNum=aivNum) 必失败；它通过 ⇒ 一致 |
| Blaze 调度器尾块切分算错 | 对 linear_beta_off 与 single_expert（通过）逐轨迹推导：末组 16×64 尾块同样切 4×4（mSplit=4,nSplit=16），块→核映射完全同构，仅起始核不同；example_small 尾组切分亦同构 |
| golden 公式 / 打包 / scale 编码 | 同一 K/N 组合（256,64）通过 3 例失败 2 例，若打包或编码错则应全错；专家偏移 perGroupBOffset=Align32(N)×Align16(K) 与预处理写入步长一致 |
| 数据分布 / 数值路径 | 失败与通过用例共享同一随机分布（同 K 同 σ）；business（更大数值范围）通过 |

**唯一与 9/9 结果完全相关的变量：tiling baseM / baseN（即 Blaze `mmOp_.Init` 的 l0Shape
与 epilogue/工作区槽位几何）**：

| 用例 | totalM | tiling baseM | baseN | 结果 |
| --- | --- | --- | --- | --- |
| example_small / single_expert / single_row | 8/16/1 | 16 | 64 | PASS |
| **uneven_groups** | **37** | **48** | **128** | **FAIL** |
| m_tail_baseM | 300 | 256 | 256 | PASS |
| **linear_beta_off / activate_right** | **32** | **32** | 64 | **FAIL** |
| wide_n_3072 | 64 | 64 | 256 | PASS |
| business_decode_1024 | 1024 | 256 | 256 | PASS |

关键佐证：上游 S8S4 生产路径（`GroupedS8S4BasicApiTiling::SetBasicBlock`，ops-transformer
grouped_weight_quant_batch_matmul_tiling.cpp:2345）公式与本算子相同，但生产业务
M≥1024/N≥6144 恒产生 baseM=256/baseN=256——**失败簇 {32,48}×{128} 正是上游从未运行过的
tile 几何**；通过簇 {16,64,256}×{64,256} 为已验证值。（注：baseM 只影响 L1/L0 槽位尺寸、
AIV epilogue UB 与 per-core workspace 步长，调度器每组经 PrepareScheduler 重算 curBaseM；
micro 级机理（疑似 dav3510 fixpipe/L0 路径对 M0∈{32,48} 的未验证边角）需上游复现，
本轮以经验网格收敛。）

## 2. 修复内容

### 2.1 op_host/op_tiling/grouped_matmul_situ_quant_tiling.cpp

1. `SnapBaseMToValidatedGrid` / `SnapBaseNToValidatedGrid`：baseM 吸附 {≤16→16,
   ≤64→64, 其余→256}；baseN 吸附 {≤64→64, 其余→256}。**已通过 6 例的 tiling 逐字节
   不变**（16/64/256、64/256 全部落在新网格上），失败 3 例移入已验证几何
   （linear_beta_off/activate_right → 64×64，与通过例 single 系/wide_n 同构；
   uneven_groups → 64×256）。
2. kL1 对齐生产公式 `min(256, CeilAlign(K,128))`（对本仓全部 K≥256 取值不变），
   替换原 `CeilAlign(min(K,256),256)`（K<256 时会虚增至 256 的顺序问题）。
3. 补齐基线（swiglu_v2 arch35 tiling CheckCoreNum）同款 **AIC:AIV=1:2 核比校验**：
   失配时显式报错，替代 stage-2 行覆盖静默丢行。

### 2.2 tests/st/test_grouped_matmul_situ_quant_precision.py

1. **业务 shape 全覆盖**（单算子口径，E=14/K=3584/N=6144，groupList 按均分+余数）：
   - 1024：默认矩阵（business_decode_1024，原有）
   - 21504 / 25600：`--large` / `GMSQ_RUN_LARGE=1`
   - 516096 / 512000：`--full` / `GMSQ_RUN_FULL=1`（golden 分块 4096 行/专家，
     峰值 ~7GB 主机内存；NPU 侧 gmmOut workspace ~6.4GB）
2. **失败结构化诊断 `[FAIL-DETAIL]`**：按专家段统计坏行 + 首/末坏行 + 首坏行元素级明细
   + scale 明细。解读口径：
   - 坏行整段集中于某专家/连续带 → stage-1 块覆盖或 weight/scale 专家偏移；
   - 均匀散布小差 → 数值路径（fixpipe/激活）；
   - 仅 scale 超差 → absmax 元素或动态量化 scale 舍入。
3. **超大 shape 内存安全**：M>200000 走分块比较（`_y_stats_chunked`，16K 行/块，
   判据与 assert_close(rtol=0,atol=1) 完全等价），避免 assert_close 整型上抛一次
   物化 ~6.3GB int32 差阵；随机数据以 dtype=int8 直生成，规避 516096×3584 的
   int64 中间体（~7.4GB）。
4. 精度标准不变（严格对齐 dequant_situ_quant）：y rtol=0/atol=1；scale rtol=5e-3/atol=1e-5。

## 3. 复跑指引

```bash
# tiling 变更需重编安装算子
bash build.sh -R matmul/grouped_matmul_situ_quant -cu ascend950
pytest -sv matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py
GMSQ_RUN_LARGE=1 pytest -sv ...   # +21504/25600
GMSQ_RUN_FULL=1  pytest -sv ...   # +516096/512000（约 3-8 分钟/例 golden）
```

## 4. 若复跑仍失败的判定表（配合 FAIL-DETAIL）

| FAIL-DETAIL 形态 | 结论 | 下一步 |
| --- | --- | --- |
| 三例转绿 | tile 几何假设成立 | 结案；可回馈上游 ops-tensor 文档化 baseM 合法网格 |
| activate_right 坏元素呈 gate/up 互换模式 | 属性未达 kernel（本轮已排除静态链路，需运行时实证） | 查 tiling 日志 dsq.activateLeft / GetAttrPointer<bool> |
| 坏行集中于末组尾块行带 | SWAT UpdateTailTile 尾切分缺陷 | 上游 ops-tensor block_scheduler_gmm_swat_with_tail_split.h |
| 散点小差（>1 但 <4） | fixpipe M1 数值模型偏差 | 调整 golden 或对齐上游 wqgmm verify 容差口径 |

## 5. 遗留

- 根因的 micro 级定位（dav3510 fixpipe/tensor-API 对 M0∈{32,48} 的具体行为）需上游
  （ops-tensor）用 UT `test_gmm_fixpipe_quant` 加 baseM∈{32,48} 用例复现后回馈。
- 空专家（groupList 含 0）仍为 Phase-2 已知限制，业务 5 shape 均匀/余数分布不触发。
