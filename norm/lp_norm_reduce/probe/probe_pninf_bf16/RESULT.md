# probe_pninf_bf16 穿刺验证结果（迭代二 · 穿刺3）

**状态**: ✅通过

## 任务信息

| 项 | 内容 |
| --- | --- |
| Task Name | probe_pninf_bf16（迭代二穿刺3，与 A1-Main 并行，互不依赖） |
| TilingKey | P_NINF（TemplateNum=4，p=INT_MIN=-2147483648（-inf 映射）→ y=min\|x\|，编号照抄 V2） |
| Dtype | bfloat16（x ≡ y，升 FP32 计算：Cast(bf16→fp32) → Abs → ReduceMin(fp32) → Cast(bf16, RINT)） |
| Memory Strategy | double_buffer（atvoss ReduceSch 内建乒乓双缓冲：PRE_MTE2_NUM_TOTAL×2，UB 由框架统一规划） |
| 验证目标 | ① P_NINF min 路径；② 空 Tensor × ±inf tiling 期报错语义；③ sum 类分支空输入 → 0（对照） |
| 运行环境 | NPU（Ascend950PR 真机，NPU 0，CANN cann-9.2.0，bisheng ASC `__vector__` 直调） |

## 验证摘要

| 验证项 | 结果 | 详情 |
| --- | --- | --- |
| 编译 | ✅通过 | bisheng ASC（`__vector__` 直调 + prelude 补齐，复用迭代一方案）一次通过，`--npu-arch=dav-3510`，3 个 kernel（pninf normal / p2 empty / pninf empty）完整实例化 |
| NPU min 路径 | ✅通过 | 8/8 case 全部通过，**abs_err = 0（bitwise 精确，严于 BF16 容差 5e-3）**，含 20/17/196 chunks 的 R 分载 + UpdateCache(Min) 合并路径 |
| 空 Tensor × ±inf 报错语义 | ✅通过（方法见下节） | 等价 host 侧 tiling 检查函数单元验证 15/15 PASS（报错域 6 + 不报错域 9，含决议 Option 2 收窄边界）+ kernel 空遍历行为佐证 |
| sum 类空输入 → 0（对照） | ✅通过 | P2 Empty pattern NPU 实测：outSize=1（spec b3）与 outSize=6（spec b6，两块填充循环）均输出 bf16 0.0 |
| 确定性 | ✅通过 | 同 tiling 连续 2 次运行输出 bitwise 一致（basic/big_r，spec determinism.bitwise_reproducible 锚定） |
| Design Contract 合规 | ✅通过 | DAG 无 Maxs（epsilon 夹紧为 LpNormUpdate 职责）；tiling data `{ReduceOpTilingData reduceTiling; float p;}` 无 recp/epsilon；Empty 填充值 P_NINF=INFINITY / P2=0.0f（§3.5 步骤 5）；仅 950 |

## 空 Tensor × ±inf 报错语义验证方法与限制（任务书 ②，如实记录）

**限制**：Kernel 直调工程无 TilingContext / tiling 注册函数，无法原样触发主线
`lp_norm_reduce_tiling_arch35.cpp` 的 `OP_LOGE + GRAPH_FAILED`（该报错由 GE 框架在 tiling 执行期
返回，直调层不存在该执行点）。按任务书给定口径，采用**双证据组合**验证：

**证据 1 —— 等价 host 侧检查函数单元验证（判定逻辑验证）**：
`ProbeCheckEmptyInfError(p, shape, axesRaw)`（op_host/lp_norm_reduce_probe.asc）逐行对齐
DESIGN.md §3.4 步骤 3 + issue_20260904 决议 Option 2 收窄报错域：

```
(p == INT_MAX || p == INT_MIN) && (任一归约维长度 == 0 || (axes 为空 && totalNum == 0))
    → OP_LOGE + GRAPH_FAILED（attribute_value_out_of_range）
```

（判定链含 axes 负轴归一 +rank 与保序去重，归一先于报错域判定，对齐主线 tiling 层落地形态。）
15 个判定向量全部通过——报错域内 6 个（spec b4/b5/b7 + b7 对称补全 + 全空 (0,0) + 负轴归一后
归约维长度 0）与报错域外 9 个（b8c 非归约维空×±inf → 空输出不报错（决议收窄点）、b3/b6 sum 类
空输入、非归约维空 axes=[0]/[2]、正常 shape、重复 axes 去重）。结果存
`build/output/empty_inf_check_result.txt`，verify_result.py 断言 15/15 PASS。

**证据 2 —— kernel 初值/空遍历行为佐证（行为边界验证）**：
Empty pattern kernel（`ReduceSch<true,false,0,0,0,Dag>` → `IsEmpty()` → `ProcessEmpty`，
等价注册式流中框架 DoReduceTiling 对空 Tensor 产出的 Empty pattern TilingKey）NPU 实测：

| 场景 | tiling | kernel 实测行为 | 语义佐证 |
| --- | --- | --- | --- |
| [0,4]×[-1]×p=INT_MIN（b8c，不报错域） | outSize=0 | 64B 哨兵原样保持（**不写输出**） | 非归约维空 → 空 Tensor 输出（决议 Option 2；reduce_tensor_empty.h L89-91 outSize<=0 直接 return） |
| [0,4]×[]×p=INT_MIN（b5，报错域）**若未被 tiling 拦截** | outSize=1 | 静默填充 INFINITY → 输出 bf16 +inf(0x7F80) | **反证 tiling 期检查必要性**：min 无单位元，无检查时空输入×-inf 会静默输出 +inf 而非报错——真实算子流由证据 1 的检查在 tiling 期拦截（kernel 层 INFINITY 仅为死路径兜底，DESIGN §3.5 步骤 5 保持 V2 形态） |
| [0,4]×[]×p=2（b3）/ [2,0,3]×[1]×p=2（b6） | outSize=1 / 6 | 输出 bf16 0.0（CAST_RINT 特判填充路径） | sum 类空输入 → 0（sum 单位元，任务书 ③） |

**结论**：报错域判定逻辑（证据 1，将原样迁入主线 tiling）+ kernel 层行为边界（证据 2）共同
支撑空 Tensor × ±inf 报错语义成立；OP_LOGE/GRAPH_FAILED 的端到端报错通路本身由主线 tiling UT
（迭代二 wave2 `test_lp_norm_reduce_tiling_arch35.cpp` 断言 GRAPH_FAILED）与 ST L2 #1-#4 用例承接，
不在直调穿刺验证范围（限制如实记录）。

## 关键指标（min 路径精度明细，BF16 atol=rtol=5e-3）

| case | shape | R chunks | actual (bf16 bits) | golden (numpy min\|x\|) | abs_err | 结果 |
| --- | --- | --- | --- | --- | --- | --- |
| basic（锚定①） | [4] all_same(2.5) | 1 | 0x4020 (2.5) | 2.5 | **0** | PASS |
| neg | [2,2] [-3,1.5,-0.5,2] | 1 | 0x3f00 (0.5) | 0.5 | **0** | PASS |
| zero | [4] [0,-2,3.5,-0] | 1 | 0x0000 (0.0) | 0.0 | **0** | PASS |
| 3d | [7,5,3] 随机 | 1 | 0x3ca6 (0.020263671875) | 同左 | **0** | PASS |
| big_r | [10000] 随机 | 20 | 0x399d (0.000299454) | 同左 | **0** | PASS |
| r8193 | [8193] 随机 | 17 | 0x399a (0.000293732) | 同左 | **0** | PASS |
| r100k | [100000] 随机 | 196 | 0x3799 (1.8239e-05) | 同左 | **0** | PASS |
| scalar | [] 0 维 -3.5（storage {1}） | 1 | 0x4060 (3.5) | 3.5 | **0** | PASS |

max_abs_error = **0（全部 bitwise 精确）**；matched_ratio = 1.0。理论上 min 选择语义无累加误差，
bf16→fp32 升精度无损、fp32→bf16 RINT 对已可表示值无损，实测与理论一致（DESIGN §5.2
"P_INF/P_NINF 无累加误差，误差仅来自升精度与输出 cast 舍入"——本例该两项舍入均为零）。

空 Tensor 语义断言 4/4 PASS（见上表）；±inf 报错判定 15/15 PASS；确定性 bitwise PASS。

## 框架接入方式结论（可复用到主线 A1-Main 迭代二整合）

1. **P_NINF bf16 实例化**：`ReduceSch<true, false, AR_PATTERN(11), A1R0(10), 1,
   LpNormReducePNInfDag<bfloat16_t, float, bfloat16_t>::OpDag>` + `Process(INFINITY)`——
   bf16 升 fp32 计算（V2 `GetPromoteType<bfloat16_t>::T=float` 先例），AR normal tiling 构造
   复用迭代一 fp32 穿刺字段语义（ubFactorR=512、basicBlock=8192、resultBlock=2048，dtype 尺寸
   换算后全部成立），**bf16 × atvoss × bisheng `__vector__` 直调编译链一次通过**。
2. **P_NINF DAG** = V2 `LpNormV2PNInfDag` 删尾节点（Maxs/epsilon）前缀子集：
   `CopyIn → Cast(fp32) → Abs → ReduceMinOp → Cast(bf16, RINT) → CopyOut`，无新增原语。
3. **Min 族框架机制 NPU 实测闭环**：尾块对齐 padding=+INFINITY（`GetPaddingValue<float>`，
   reduce_operator.h L556-578，不污染 min 结果——含零 case 输出精确 0.0 佐证）、
   跨 chunk 合并 `DoCaching REDUCE_OP_MIN`（MicroAPI::Min，196 chunks 二叉树折叠顶层精确）、
   二分尾部配对 `BisectionPreHandle`（`AscendC::Min`，17 chunks bisectionPos=16+tail=1 精确）。
4. **Empty pattern 直调验证方式**：`ReduceSch<true,false,0,0,0,Dag>` 三元组即 Empty pattern
   （`IsEmpty() = PatternID==0 && LoopARCount==0 && LoopInnerARCount==0`），tiling 仅需
   outSize/ubFactorA/factorA*/basicBlock 字段；bf16 输出走 `ReduceTensorEmpty` 的
   CAST_RINT 特判填充路径（reduce_tensor_empty.h L55-56）——主线无需额外代码，框架内建。

## 覆盖映射（DESIGN.md §3.4/§3.5 / spec.yaml boundary_conditions 切片）

| 验证点 | 覆盖 case |
| --- | --- |
| 任务书锚定①（[4] all_same(2.5)，p=INT_MIN → 2.5） | basic（bitwise 2.5） |
| min\|x\| 对符号不敏感（min 取自负数元素） | neg（0.5） |
| 含零元素 → min=0（尾部 padding +inf 不污染） | zero |
| 非常规 shape 随机数据 golden 对比 | 3d |
| R 分载 chunk 循环 + Min 二叉树折叠（20/17/196 chunks，含二分尾部配对与 cacheCount=8 层边界） | big_r / r8193 / r100k |
| 0 维标量输入（storage shape {1}，EnsureNotScalar 先例） | scalar |
| spec b3（空 Tensor × p=2 → 0）/ b6（归约维长度 0 → 0） | empty_p2_b3 / empty_p2_b6（NPU） |
| spec b4/b5/b7（空 Tensor × ±inf → raises_error） | 检查单元验证 6 报错域向量（含负轴归一命中） |
| spec b8c（非归约维空 × ±inf → 空输出不报错，决议 Option 2） | 检查单元验证 2 向量 + empty_pninf_b8c kernel 不写佐证 |
| spec determinism（bitwise_reproducible） | basic/big_r 两次运行 bitwise 一致 |

## 交付物

```text
probe_pninf_bf16/
├── CMakeLists.txt                          # ASC 直调工程（dav-3510，atvoss include 路径）
├── run.sh                                  # 一键：编译(-j16) → gen_data → NPU 运行 → verify
├── op_kernel/
│   ├── lp_norm_reduce_probe_prelude.h      # __vector__ 直调 cce 环境补齐（复用迭代一方案）
│   ├── lp_norm_reduce_probe_tiling.h       # {ReduceOpTilingData reduceTiling; float p;}
│   ├── lp_norm_reduce_probe_dag.h          # P_NINF DAG（删 Maxs）+ P2 对照 DAG
│   └── lp_norm_reduce_probe_kernel.asc     # 3 kernel：pninf normal / p2 empty / pninf empty
├── op_host/
│   ├── data_utils.h                        # 文件读写工具
│   └── lp_norm_reduce_probe.asc            # host main：±inf 检查单元验证 + min/empty case 执行
├── scripts/
│   ├── gen_data.py                         # bf16 输入生成（RNE 网格，golden 由位反算）
│   └── verify_result.py                    # 三段验证：min 精度 / 空语义断言 / 结果文件断言
└── build/                                  # 编译产物 + 输入输出 + run.log（可 run.sh --skip-build 复用）
```

## 复现方式

```bash
bash /workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce/probe/probe_pninf_bf16/run.sh
# 或跳过编译：
bash .../run.sh --skip-build
```

## 结论

P_NINF（p=INT_MIN，min\|x\|）× bfloat16 × double_buffer 在 atvoss ReduceSch 框架上
**编译、NPU 运行、精度（bitwise 精确）、空 Tensor 语义、确定性全部通过**；空 Tensor × ±inf
报错语义按直调层可行口径（等价 host 检查函数单元验证 + kernel 空遍历行为佐证）验证成立，
报错域与 issue_20260904 决议 Option 2 收窄口径一致；**穿刺结论为成功，可复用到主线 A1-Main
迭代二整合**（P_NINF bf16 实例化矩阵、Empty 填充值 INFINITY/0.0f、tiling 期检查逻辑原样迁入）。
