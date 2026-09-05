# probe_p0_bf16 穿刺验证结果（迭代二 · 穿刺1）

**状态**: ✅通过

## 任务信息

| 项 | 内容 |
| --- | --- |
| Task Name | probe_p0_bf16（迭代二穿刺1，与 A1-Main 主线并行，互不依赖） |
| TilingKey | P0（TemplateNum=0，非零元素计数分支，编号照抄 V2） |
| Dtype | bfloat16（升 fp32 计算链：Cast<float> → fp32 域 Compare/Select/ReduceSum → Cast<bfloat16_t, RINT>） |
| 归约场景 | p=0，axes=[] → 全轴归约（合轴后 A0=1、R=totalNum → AR normal，DESIGN.md §3.5 全轴场景映射） |
| Memory Strategy | double_buffer（atvoss ReduceSch 内建乒乓双缓冲：PRE_MTE2_NUM_TOTAL×2，UB 由框架统一规划） |
| 复用框架 | probe_p2_fp32_fullaxis（prelude 头方案：bisheng ASC `__vector__` 直调 + `<<<>>>` 单阶段编译），DAG 替换为 P0 |
| 运行环境 | NPU（Ascend950PR 真机，NPU 0，/dev/davinci6，CANN cann-9.2.0） |

## 验证摘要

| 验证项 | 结果 | 详情 |
| --- | --- | --- |
| 编译 | ✅通过 | bisheng ASC（`__vector__` 直调）+ atvoss ReduceSch + P0 DAG（Compare/Duplicate/Select 计数链）完整编译，`--npu-arch=dav-3510` |
| NPU 运行 | ✅通过 | 10/10 case 全部在真机执行完成，无 AIC error / 超时 / 挂死 |
| 精度比对 | ✅通过 | **全 case bitwise 一致**（输出 bf16 位型 == 期望计数位型；计数均为精确非负整数） |
| IEEE 计数语义 | ✅通过 | -0.0 记 0、denormal 记 1、NaN 记 1、±inf 记 1（Compare EQ 的 IEEE 语义与 numpy golden 一致） |
| R 分载路径 | ✅通过 | [10000]→20 chunks、[8193]→17 chunks（bisectionPos=16 + tail=1 尾部配对）计数精确 |
| 确定性 | ✅通过 | 同 tiling 两次运行输出 diff -r bitwise 一致（spec determinism.bitwise_reproducible 锚定） |
| Design Contract 合规 | ✅通过 | P0 DAG 无 Maxs/无 SetVar/无 Sqrt/无 epsilon（= V2 P0Dag 删尾节点前缀子集）；tiling data `{ReduceOpTilingData reduceTiling; float p;}`；仅 950 |

## 关键指标（精度明细）

| case | 输入（bf16） | R chunks | actual | golden | actual_bits | expect_bits | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| basic（锚定） | [4] [1.5,-2.5,3.0,4.0] 全非零 | 1 | 4.0 | 4 | 0x4080 | 0x4080 | PASS |
| with_zero（锚定） | [4] [2,0,3,5] 含零 | 1 | 3.0 | 3 | 0x4040 | 0x4040 | PASS |
| zero_all | [4] 全零 | 1 | 0.0 | 0 | 0x0000 | 0x0000 | PASS |
| scalar | [] 0 维 3.5（storage {1}） | 1 | 1.0 | 1 | 0x3F80 | 0x3F80 | PASS |
| single_zero | [1] 单零 | 1 | 0.0 | 0 | 0x0000 | 0x0000 | PASS |
| edge | [8] [-0.0,denorm,NaN,+inf,-inf,2.0,-0.0,0.0] | 1 | 5.0 | 5 | 0x40A0 | 0x40A0 | PASS |
| 3d | [7,5,3] 63 非零/42 零 | 1 | 63.0 | 63 | 0x427C | 0x427C | PASS |
| count256 | [300] 256 非零 | 1 | 256.0 | 256 | 0x4380 | 0x4380 | PASS |
| big_r | [10000] 200 非零 | 20 | 200.0 | 200 | 0x4348 | 0x4348 | PASS |
| r8193 | [8193] 250 非零 | 17 | 250.0 | 250 | 0x437A | 0x437A | PASS |

全部 10 case **逐位一致（bitwise）**；matched_ratio = 1.0；确定性两次运行 diff -r 无差异。

## 实现方式（Design Contract 符合性）

按 DESIGN.md §8 Design Contract / §3.5 逐条对照：

- **Programming Model**：atvoss `ReduceSch` 模板框架实例 `ReduceSch<true, false, AR_PATTERN=11, A1R0=10, LoopInnerARCount=1, P0Dag<bfloat16_t, float, bfloat16_t>::OpDag>`，无手写 kernel 分支；仅 dav-3510；无 `TILING_KEY_IS`/`BEGIN_TILING_DATA_DEF`（直调显式模板参数 + 手工 tiling struct）。
- **Compute Chain**：P0 DAG = V2 `LpNormV2P0Dag` 删除尾节点（`OpMaxs` epsilon 夹紧）后的前缀子集：`CopyIn → Cast<float>(NONE) → Compare<uint8_t,float,EQ>(x, 0) → Duplicate<float>(0) → Select<uint8_t,float,TENSOR_SCALAR>(mask, 0, 1) → ReduceSumOp → Cast<bfloat16_t,RINT> → CopyOut`——计数语义 `y = Σ(|x|≠0 ? 1 : 0)`（0^0 记 0）；常量编号照抄 V2（TEMPLATE_P0=0 / COMPARE_MODE_EQ=2 / SEL_MODE_TENSOR_SCALAR=1）。
- **dtype 实例化**：BF16 全分支升 FP32（DESIGN.md §3.5 promote 规则 `bfloat16_t→float`），kernel 侧模板参数直接注入 `<bfloat16_t, float, bfloat16_t>`（注册式工程由 DTYPE_X/DTYPE_Y 宏承载，直调等价）；**无 SetVar**（P0 不消费 Var——Maxs 已删，DESIGN.md §3.5 步骤 4）。
- **API Constraints**：仅使用 DESIGN.md §3.7 验证记录内 API（`ReduceSch`/`Vec::CopyIn`/`Vec::Cast`/`Vec::Compare`/`Vec::Duplicate`/`Vec::Select`/`Vec::ReduceSumOp`/`Vec::CopyOut`/`Bind`/`Elems`/`DAGSch`/`MemOptCfg`/`MAKE_CONST`）；`Vec::Maxs` 未使用（红线：epsilon 夹紧是 LpNormUpdate 职责）。
- **Precision Strategy**：bf16 升 fp32 计数（Compare/Select/ReduceSum 全 fp32 域，计数 ≤ 2^24 内整数累加精确），RINT cast 回 bf16；计数 ≤ 256 = 2^8 均在 bf16 精确整数表示域（7 bit 尾数 + 隐含 1）内 → "精确非负整数"与 bitwise 断言等价成立。
- **Memory Strategy**：框架内建乒乓双缓冲（`ReduceSch::Init` 内建 `InitBuffer(preBufSize + postBufSize + resBufSize + CACHE_BUF_SIZE 16KB)`）；P0@BF16 preBuf 系数 10（Ratio=4B/2B=2，N_temp=4：Cast/Compare/Duplicate/Select，DESIGN.md §3.10 节点计数表）：10×8KB + 3×2KB + 16KB = 102KB ≤ 248KB；workspace 16MB（normal 路径不写）。
- **tiling 构造**（AR normal 全轴，姊妹穿刺 probe_p2_fp32_fullaxis 同款白盒推导 + NPU 实测闭环）：`shape=[1, totalNum]`、`stride=[totalNum, 1]`、`ubFactorA=1`、`ubFactorR=512`、`factorRCntPerCore = CeilDiv(R, ubFactorR)`、`basicBlock=8192`（≥ 512×2B 单 chunk 装入）、`resultBlock=2048`（fp32 resBuf 1×CeilAlign(512,8)×4B）、`groupR=1`、`outSize=1`、`useNddma=0`、`coreNum=1`。
- **Empty 填充值**：`Process(0.0f)`（非零计数空集为 0 = sum 单位元，DESIGN.md §3.5 步骤 5；本穿刺输入均非空，空输入路径由主线/穿刺3 覆盖）。

## 关键发现（含对主线 A1-Main / 姊妹穿刺的传导价值）

1. **bf16 升精度计算链闭环（DESIGN_PREP §3.5(a) 残留风险 #1 实测回归）**：
   `Cast<float, bfloat16_t, CAST_MODE_NONE>`（升精度）与 `Cast<bfloat16_t, float, CAST_MODE_RINT>`（降精度）在 dav-3510 真机实测可用且语义正确——**bf16 直接以 `Dag<bfloat16_t, float, bfloat16_t>` 模板参数实例化编译运行通过**（直调工程；注册式工程 tiling 侧结构等价用法 `Dag<half, float, half>` 的论证因此获得 kernel 侧实证背书）。
2. **Cast 无 FTZ（flush-to-zero）**：bf16 denormal（0x0001，≈9.18e-41）升精度后非零、被正确计数——cast_none 链路 denormal 保形，与 numpy golden（fp32 denormal ≠ 0）一致。ST 的 bf16 极值用例可按 IEEE 语义直接断言。
3. **Compare EQ 的 IEEE 语义在硬件上成立**：-0.0 == 0 → 记 0；NaN == 0 → false → 记 1；±inf ≠ 0 → 记 1。P0 计数语义与 `np.count_nonzero`（IEEE 口径）逐位一致，golden 可直接用 numpy 计数。
4. **2 字节 dtype × 核内 R 分载（ubFactorR=512 chunk）组合首验通过**：bf16 输入 + LoopInnerARCount=1 分载路径（20 chunks 二分累加 / 17 chunks bisectionTail 尾部配对）计数精确——填补迭代一 fp32（分载×4B）与 fp16（2B×全载）两穿刺的未覆盖象限；DataCopyPad 尾块 padding 0 对计数无污染（padding 单位元 0 == 计数单位元 0，P0 天然免疫 padding 噪声）。
5. **P0 输出精确域边界**：计数 ≤ 256（2^8）时 bf16 输出精确整数、可 bitwise 断言；计数 > 256 时受 bf16 7-bit 尾数限制（如 fp32 10000 → bf16 RINT 9984）——**这是输出 dtype 的固有表示属性（全分支一致），非算子缺陷**；ST 的 P0 bf16 用例建议计数控制在 ≤ 256（spec extreme_inputs 锚定 4.0 已满足），>256 的计数差按 README caveat 口径处理。
6. **框架接入方式复用结论**（与迭代一穿刺一致，P0 分支补充验证）：prelude 头方案（`__CCE_AICORE__=3510` 版本号宏 + `MicroAPI = Reg` 别名，TU 首个 include）对含 Compare/Duplicate/Select 节点的 DAG 同样有效；tiling 手工构造字段集不变。

## 覆盖映射（DESIGN.md §3.5 / spec.yaml 切片）

| 验证点 | 覆盖 case |
| --- | --- |
| 任务书锚定 1（[4] 全非零 → 计数 4.0） | basic |
| 任务书锚定 2（[2,0,3,5] → 计数 3.0） | with_zero |
| 0^0 计数语义（0 元素记 0，非 numpy 默认 1） | with_zero / zero_all / single_zero |
| zero_input 不变量（计数 0） | zero_all / single_zero |
| 0 维标量输入（storage shape {1}，EnsureNotScalar 先例） | scalar |
| IEEE 边界值（-0.0/denormal/NaN/±inf） | edge |
| 非常规 shape 混合零元素 | 3d |
| bf16 精确整数表示上界（2^8） | count256 |
| R 分载 chunk 循环 + 二分累加（20 chunks） | big_r |
| 二分尾部配对（bisectionPos=16 + tail=1） | r8193 |
| 确定性（bitwise reproducible） | 全部（两次运行 diff -r） |

## 遗留与边界（非本穿刺范围，主线/姊妹穿刺承接）

- 空 Tensor × P0（输出 0，sum 单位元）与空 Tensor × ±inf tiling 期报错：主线 tiling 层 + 穿刺3（probe_pninf_bf16）覆盖。
- 非全轴（内层轴/负轴）× P0：AR 尾轴路径已由迭代一穿刺2 在 P2 上验证（pattern 通用），主线 7 分支矩阵覆盖。
- group 两阶段（R 跨核 + workspace 合并）× P0：单核 normal 路径 cache 层边界内（详见迭代一穿刺1 结论 2），主线接 `Tiling4ReduceOp<Dag>` 真实路径。
- bf16 × {P_INF, P_NINF, P_OTHER}：姊妹穿刺 probe_pinf_bf16 / probe_pninf_bf16 / probe_pother_negp_bf16 覆盖。

## 交付物

```text
probe_p0_bf16/
├── CMakeLists.txt                          # ASC 直调工程（dav-3510，atvoss include 路径）
├── run.sh                                  # 一键：编译(-j16) → gen_data → NPU 运行 → bitwise 验证 → 确定性验证
├── op_kernel/
│   ├── lp_norm_reduce_probe_prelude.h      # __vector__ 直调模式 cce 环境补齐（TU 首个 include，复用迭代一）
│   ├── lp_norm_reduce_probe_tiling.h       # {ReduceOpTilingData reduceTiling; float p;}
│   ├── lp_norm_reduce_probe_dag.h          # P0 DAG（V2 P0Dag 删 Maxs 尾节点，Compare+Select 计数链）
│   └── lp_norm_reduce_probe_kernel.asc     # ReduceSch<AR, A1R0, 内层R1> × P0Dag<bfloat16_t,float,bfloat16_t>
├── op_host/
│   ├── data_utils.h                        # 文件读写工具
│   └── lp_norm_reduce_probe.asc            # host main（tiling 手工构造 + <<<1, nullptr, stream>>> 直调，bf16 raw IO）
├── scripts/
│   ├── gen_data.py                         # 10 case bf16 输入生成（RNE 编码 + IEEE 边界位型 + 精确非零计数）
│   └── verify_result.py                    # bitwise 计数验证（golden=numpy 独立计数 + 生成期锚定双重校验）
└── build/                                  # 编译产物 + 输入输出（可 run.sh --skip-build 复用）
```

## 复现方式

```bash
bash /workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce/probe/probe_p0_bf16/run.sh
# 或跳过编译：
bash .../run.sh --skip-build
```

## 结论

P0 分支（非零元素计数，Compare EQ + Select 计数语义，0^0 记 0）× bfloat16 升精度计算链 × axes=空全轴归约
在 atvoss ReduceSch 框架上**编译、运行、精度（bitwise）、IEEE 边界语义、确定性全部通过**，
框架接入方式（ReduceSch 模板参数 + AR normal tiling 构造 + P0 前缀子集 DAG）与 DESIGN.md §3.2/§3.5/§3.10 一致，
**穿刺结论为成功，可复用到主线 A1-Main（迭代二 7 分支矩阵的 TEMPLATE_P0 实例化）**。
