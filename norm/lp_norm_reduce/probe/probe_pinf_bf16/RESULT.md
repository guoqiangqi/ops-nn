# probe_pinf_bf16 穿刺验证结果（迭代二 · 穿刺2）

**状态**: ✅通过

## 任务信息

| 项 | 内容 |
| --- | --- |
| Task Name | probe_pinf_bf16（迭代二穿刺2，与 A1-Main 并行，互不依赖） |
| TilingKey | P_INF（TemplateNum=5，p=INT_MAX=2147483647，+inf 映射 → y=max\|x\|，编号照抄 V2） |
| Dtype | bfloat16（x ≡ y，升 fp32 计算：Cast→Abs→ReduceMax 全 fp32 域，输出 cast 回 bf16/RINT） |
| Memory Strategy | double_buffer（atvoss ReduceSch 内建乒乓双缓冲：MTE2 输入缓冲 ×2，UB 由框架统一规划） |
| 验证目标 | P_INF max 路径 × bf16 升精度结构等价（V2 tiling L170-173 `Dag<half, float, half>` 先例 → kernel 侧 `Dag<bfloat16_t, float, bfloat16_t>` 实测，DESIGN_PREP §3.5(a) 白盒结论回归） |
| 输入规格 | x.shape=[4] all_same(2.5)，p=2147483647，axes=[] → 期望 2.5；另测含负值/混合幅值输入验证 max(abs) 语义 |
| 运行环境 | NPU（Ascend950PR 真机，NPU 0，CANN cann-9.2.0，bisheng `--aicore-only` + 纯 CXX host 两阶段编译） |

## 验证摘要

| 验证项 | 结果 | 详情 |
| --- | --- | --- |
| 编译 | ✅通过 | `--aicore-only` 编译 kernel（atvoss ReduceSch + `PInfDag<bfloat16_t, float, bfloat16_t>` 完整实例化，device binary 24368 B）+ CXX host，一次通过无告警 |
| NPU 运行 | ✅通过 | 9/9 case 全部在真机执行完成，无 AIC error / 超时 / 挂死 |
| 精度比对 | ✅通过 | **9/9 case bitwise 精确**（max_abs_err=0，远优于 BF16 容差 rtol/atol 5e-3；任务书"期望 bitwise 或近 bitwise"达成上界） |
| max(abs) 语义 | ✅通过 | 负值/正负对称（[-3.5,3.5,-2,2]→3.5）、混合幅值最大幅值来自负值元素（[0.5,-8.25,3,-1,8.25,-0.125]→8.25）、全零（→0）均正确 |
| bf16 升精度结构等价 | ✅通过 | `Dag<bfloat16_t, float, bfloat16_t>` 真实 dtype 实例化编译运行通过；`Cast<float,bf16,NONE>`（升）与 `Cast<bf16,float,RINT>`（降）双向链路 NPU 实测正确 |
| R 分载 Max 跨 chunk 合并 | ✅通过 | 17/20/196 chunks 三档（含 bisectionTail 尾部配对与 cacheCount=8 层边界）bitwise 精确——Max 的 DoCaching（`MicroAPI::Max`）/BisectionPreHandle 路径正确 |
| 确定性 | ✅通过 | 同 tiling 连续 2 次运行 9 case 输出 md5 一致（bitwise reproducible，spec determinism 锚定） |

## 关键指标（精度明细）

| case | shape | R chunks | actual（bf16 bits） | golden | bitwise |
| --- | --- | --- | --- | --- | --- |
| basic（锚定） | [4] all 2.5 | 1 | 2.5 (0x4020) | 2.5 | ✅ |
| neg | [4] [-3.5,3.5,-2,2] | 1 | 3.5 (0x4060) | 3.5 | ✅ |
| mixed | [6] 混合幅值 | 1 | 8.25 (0x4104) | 8.25 | ✅ |
| zero | [4] 全零 | 1 | 0.0 (0x0000) | 0.0 | ✅ |
| scalar | [] 0 维 3.5（storage {1}） | 1 | 3.5 (0x4060) | 3.5 | ✅ |
| 3d | [7,5,3] 随机 | 1 | 3.390625 (0x4059) | 3.390625 | ✅ |
| r8193 | [8193] 随机 | 17 | 5.5 (0x40b0) | 5.5 | ✅ |
| r10000 | [10000] 随机 | 20 | 5.53125 (0x40b1) | 5.53125 | ✅ |
| r100k | [100000] 随机 | 196 | 6.84375 (0x40db) | 6.84375 | ✅ |

- bitwise matched = **9/9**；max_abs_error = **0**；matched_ratio = 1.0（BF16 验收口径 atol=rtol=5e-3 从严通过）
- golden 独立复算与 gen_data 落盘 golden 逐位交叉校验一致（numpy：bf16→fp32 精确升域 → max(abs) → bf16 RNT 回转）

## 实现方式（Design Contract 符合性）

按 DESIGN.md §3.5 / §8 Design Contract 逐条对照：

- **Programming Model**：atvoss `ReduceSch` 模板实例 `ReduceSch<true, false, AR_PATTERN=11, A1R0=10, 1, PInfDag<bfloat16_t, float, bfloat16_t>::OpDag>`（全轴归约合轴后 A0=1 → AR normal；LoopInnerARCount=1 核内 R 按 ubFactorR=512 分块），无手写 kernel 分支；仅 dav-3510；直调显式模板参数，无 `TILING_KEY_IS`/`BEGIN_TILING_DATA_DEF`。
- **Compute Chain**：P_INF DAG = V2 `LpNormV2PInfDag` 删除尾节点（Maxs/epsilon）后的前缀子集：`CopyIn → Cast(fp32) → Abs → ReduceMaxOp → Cast(out, RINT) → CopyOut`（任务书指定链路，无 Maxs）；不开根、不夹 epsilon（tiling struct 无 recp/epsilon 字段）；无 `ChechReduceAxisIsOne` 捷径；无 SetVar（Maxs 已删，无标量变量下发）。
- **API Constraints**：仅使用 DESIGN §3.7 验证记录内 API（`ReduceSch`/`Vec::CopyIn`/`Vec::Cast`/`Vec::Abs`/`Vec::ReduceMaxOp`/`Vec::CopyOut`/`Bind`/`Elems`/`DAGSch`/`MemOptCfg`/`Placeholder`）；`Vec::Maxs` 未使用；bf16 双向 Cast 均在 dav_3510 `CastImpl` 支持域内（cast_none 含 `Tuple<float, bfloat16_t>`、cast_round_all 含 `Tuple<bfloat16_t, float>`）。
- **Precision Strategy**：bf16 升 fp32 计算后 cast 回 bf16（RINT），输出 dtype 恒同输入；max 选择语义无累加误差——bf16→fp32 精确、max 结果必为输入某元素绝对值（精确 bf16 值）、fp32→bf16 RINT 回转精确，故 bitwise（实测 9/9 印证 DESIGN §3.2 结构等价论证）。
- **Memory Strategy**：框架内建乒乓双缓冲（`ReduceSch::Init` 统一 `InitBuffer`）；basicBlock=8192B（bf16 CopyIn chunk 512×2B=1KB + pre 阶段 Cast/Abs fp32 缓冲裕量）、resultBlock=2048B（resBuf fp32 1×512×4B）；workspace 16MB（normal 路径不写）；总 UB 用量 ≪ 248KB。

## 关键发现（可复用到主线 A1-Main / 姊妹 bf16 穿刺）

1. **bf16 升精度结构等价结论成立（风险 #1 残留实测闭环）**：`Dag<bfloat16_t, float, bfloat16_t>` 与先例 `Dag<half, float, half>` 在 atvoss 框架上编译、运行、精度全通过——tiling 侧结构等价（sizeof 相同、拓扑相同）与 kernel 侧真实 dtype（`DTYPE_X/DTYPE_Y=bfloat16` binary 注入后）两条路径均可行；主线 tiling 层可照 V2 L170-173 用 `Dag<half, float, half>` 做结构计算，kernel 层按 binary 注入的真实 dtype 实例化。
2. **P_INF bf16 精度上界为 bitwise**：升精度（bf16→fp32 截断位扩展，精确）+ max 选择语义（无累加）+ 输出 cast 回转（max 必为精确 bf16 值，RINT 恒等）三段全部无损——BF16 容差 5e-3 有巨大裕量，可作为主线 ST 的强断言参考（非 bitwise 即异常）。
3. **Max 跨 chunk 合并路径正确**：`LinearComputeR` 分载（17/20/196 chunks）下 `UpdateCache→DoCaching`（`MicroAPI::Max`）与 `BisectionPreHandle` 尾部配对（r8193 的 bisectionPos=16+tail=1）对 ReduceMaxOp 均正确，cacheCount=8 层边界（r100k）亦 bitwise——迭代一 Sum 结论可平移到 Max 算子族。
4. **空输入 ±inf 报错域不在本穿刺范围**（输入均非空、p=INT_MAX 映射分派在 host 侧固定）：主线 tiling 层 `OP_LOGE + GRAPH_FAILED` 检查（DESIGN §3.4 步骤 3）由 probe_pninf_bf16 / UT 覆盖；本穿刺 kernel 侧 `Process(0.0f)` 填充值仅为死路径兜底（DESIGN §3.5 步骤 5）。
5. **两阶段编译模型对 bf16 同样适用**：`--aicore-only` device 编译（与主线 bf16 per-dtype binary 编译路径一致）+ `aclrtBinaryLoadFromData` host 启动，无 bf16 特有编译障碍；姊妹 bf16 穿刺（P0/P_NINF/P_OTHER）可直接复用本工程框架。

## 覆盖映射（DESIGN.md §3.5 / spec.yaml 切片）

| 验证点 | 覆盖 case |
| --- | --- |
| 任务书锚定（[4] all_same(2.5)，p=INT_MAX，axes=[] → 2.5） | basic |
| max(abs) 语义：负值同幅（[-3.5,3.5]）取幅值 | neg |
| max(abs) 语义：混合幅值、最大幅值来自负值元素 | mixed |
| zero_input_zero_output 不变量 | zero |
| 0 维标量输入（storage shape {1}，EnsureNotScalar 先例） | scalar |
| 非常规 shape 随机数据 golden 对比 + 尾块非 32B 对齐 padding | 3d |
| R 分载 Max 跨 chunk 合并（bisectionTail 尾部配对 / 主体 / cacheCount=8 边界） | r8193 / r10000 / r100k |
| bf16↔fp32 双向 Cast（升精度结构等价链路） | 全部 |
| 确定性 bitwise 复现（determinism.bitwise_reproducible） | 全部（两次运行 md5 一致） |

## 交付物

```text
probe_pinf_bf16/
├── CMakeLists.txt                          # 两阶段编译工程（--aicore-only kernel + CXX host）
├── run.sh                                  # 一键：编译(-j16) → gen_data → NPU 运行×2 → verify
├── op_kernel/
│   ├── lp_norm_reduce_probe_tiling.h       # {ReduceOpTilingData reduceTiling; float p;}
│   ├── lp_norm_reduce_probe_dag.h          # P_INF DAG（V2 PInfDag 删 Maxs 尾节点）
│   └── lp_norm_reduce_probe_kernel.asc     # ReduceSch<AR, A1R0, 内层R1> × bf16 kernel 入口
├── op_host/
│   ├── data_utils.h                        # 文件读写工具
│   └── lp_norm_reduce_probe.cpp            # host main（binary 加载 + 全轴 AR tiling 构造 + 9 case）
├── scripts/
│   ├── gen_data.py                         # 9 case bf16 输入生成（uint16 位型）+ golden（max|x|）
│   └── verify_result.py                    # bitwise 判定 + BF16 容差兜底 + golden 独立复算交叉校验
└── build/                                  # 编译产物 + 输入输出（可 run.sh --skip-build 复用）
```

## 复现方式

```bash
bash /workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce/probe/probe_pinf_bf16/run.sh
# 或跳过编译：
bash .../run.sh --skip-build
```

## 结论

P_INF 分支（p=INT_MAX，y=max|x|）× bfloat16 × axes=空全轴归约在 atvoss ReduceSch 框架上**编译、运行、精度（9/9 bitwise）、确定性全部通过**；bf16 升精度结构等价（`Dag<bfloat16_t, float, bfloat16_t>`，`Dag<half, float, half>` 先例）实测成立，Max 跨 chunk 合并路径正确。**穿刺结论为成功，可复用到主线 A1-Main（迭代二全 7 分支 × 3 dtype 实例化矩阵的 P_INF × bf16 格目）与姊妹 bf16 穿刺。**
