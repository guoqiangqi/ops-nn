# probe_pother_negp_bf16 穿刺验证结果

**状态**: ✅通过

## 任务信息

| 项 | 内容 |
| --- | --- |
| 任务 | probe_pother_negp_bf16（迭代二穿刺4，与 A1-Main 并行，互不依赖） |
| TilingKey | P_OTHER（TemplateNum=6，幂路径分支：其他整数 ≥4 及负 p，编号照抄 V2） |
| Dtype | bfloat16（x ≡ y，升 FP32 计算：Cast<float,bf16,CAST_NONE> → Abs/Power/ReduceSum 全 fp32 域 → Cast<bf16,float,CAST_RINT>） |
| 归约场景 | axes=空 → 全轴归约（合轴后 A0=1、R=totalNum → AR normal，DESIGN.md §3.5 全轴场景映射） |
| Memory Strategy | double_buffer（atvoss ReduceSch 内建乒乓双缓冲 PRE_MTE2_NUM_TOTAL×2）+ **Power tmpBuffer 预留**（GetPowerTmpBufferFactorSize(true,false,false,4) → reservedNode=3/reservedSize=0，照 lp_norm_v2_tiling_arch35.cpp HandlePOther L208 用法） |
| 运行环境 | NPU（本机 Ascend950PR 真机，NPU 0，/dev/davinci6，CANN cann-9.2.0） |

## 验证摘要

| 验证项 | 结果 | 详情 |
| --- | --- | --- |
| 编译 | ✅通过 | bisheng ASC（`__vector__` 直调 + prelude 方案）+ atvoss ReduceSch 框架 + **Vec::Power（Placeholder::Var 绑定）**完整编译，`--npu-arch=dav-3510`；host 侧 `adv_api/math/power_tiling.h` 引入 + `GetPowerTmpBufferFactorSize` 链接通过 |
| NPU 运行 | ✅通过 | 11 次 launch（9 case + 2 确定性重跑）全部在真机执行完成，无 AIC error / 超时 / 挂死 |
| 负 p 幂路径（任务书①） | ✅通过 | [4] all_same(2.0) × p=-1 → **2.0（精确）** = 4×2^-1 |
| 含 0 元素 × p=-1（任务书②） | ✅通过 | [2,0,2,2] × p=-1 → **+inf 不报错**（0 的负幂语义，inf 语义比对通过；kernel 无 assert/挂死） |
| p=4 正整数其他分支（任务书③） | ✅通过 | [4] all 2.0 × p=4 → **64.0（精确）** = 4×16 |
| 精度（BF16 容差 5e-3） | ✅通过 | 9/9 case 全部 **abs_err=0（与 fp64 golden→bf16 RNE 舍入逐位一致）**，matched_ratio=1.0 |
| 确定性 | ✅通过 | 同输入同 tiling 重跑输出 bitwise 一致（运行内 2 case + **跨进程全量 11 文件 md5 一致**） |
| Power tmpBuffer 预留 | ✅通过 | UB 预算 = 框架 88064B + Power tmp 6144B = 94208B ≤ 253952B（TMP_UB_OFFSET，利用率 37%） |
| Design Contract 合规 | ✅通过 | DAG 无 Pow1（1/p 根）无 Maxs（epsilon）；tiling data `{ReduceOpTilingData reduceTiling; float p;}` 无 recp/epsilon；SetVar<float, VAR_INDEX_1> 下发指数；无 TILING_KEY_IS；仅 950 |

## 关键指标（精度明细）

| case | shape | p | chunks | actual | golden | abs_err | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| basic（任务书①） | [4] all 2.0 | -1 | 1 | 2.0 | 2.0 | 0 | PASS |
| zero_elem（任务书②） | [4] [2,0,2,2] | -1 | 1 | +inf | +inf | inf 语义一致 | PASS |
| p4_basic（任务书③） | [4] all 2.0 | 4 | 1 | 64.0 | 64.0 | 0 | PASS |
| neg_vals | [4] all -2.0 | -1 | 1 | 2.0 | 2.0 | 0 | PASS（Abs 消负号） |
| mixed_p4 | [4] [2,0,-3,1.5] | 4 | 1 | 102.0 | 102.0 | 0 | PASS（0^4=0，Σ=102.0625→bf16 RNE 102） |
| negp_random | [1000] 随机 [0.5,2.5] | -1 | 2 | 788.0 | 788.0 | 0 | PASS |
| p4_random | [1000] 随机 [0.5,2.5] | 4 | 2 | 9664.0 | 9664.0 | 0 | PASS |
| big_r_negp | [10000] 随机 [0.5,2.0] | -1 | 20 | 9216.0 | 9216.0 | 0 | PASS（分载 chunk + 二分累加 × 负 p） |
| scalar_p4 | [] 0 维 3.5（storage {1}） | 4 | 1 | 150.0 | 150.0 | 0 | PASS（3.5^4=150.0625→bf16 RNE 150） |
| basic_rep / negp_random_rep | 同 basic / negp_random | -1 | — | 0x4000 / 0x4445 | 与首次运行 bitwise 一致 | 0 | PASS（确定性） |

max_abs_error = 0（全部 case 与 golden 逐位一致）≪ BF16 容差 5e-3；matched_ratio = 1.0。

## Power tmpBuffer 预留机制结论（本穿刺核心验证点）

1. **Host 侧（照 HandlePOther 用法）**：`AscendC::GetPowerTmpBufferFactorSize(true, false, false, sizeof(float), reservedNode, reservedSize)` → 实测返回 **reservedNode=3, reservedSize=0**（tensor base + scalar exponent + fp32）。需求公式（power_tiling.h）：`maxTmpBuffer = maxLiveNodeCount × inputSize × typeSize + extraBuffer`，本 probe inputSize=ubFactorR=512 → **6144B**。
2. **Kernel 侧消费机制（白盒 + 实测闭环）**：`Vec::Power` 走 4 参 `AscendC::Power`（不带 sharedTmpBuffer）→ `PowerCommonImpl` → **`PopStackBuffer<uint8_t, TPosition::LCM>`**（kernel_pop_stack_buffer.h L42-71）——tmpBuffer 取自框架队列终点 queEndAddress 到 **TMP_UB_OFFSET(248KB)** 之间的剩余 UB。因此直调手工 tiling 的预算约束为：**框架 Buffer（preBuf+postBuf+resBuf+cache 16KB）+ Power tmp ≤ 253952B**。
3. **实测预算**：框架 88064B（preBuf≤8×8192 保守上界 + post/res 3×2048 + cache 16384）+ Power tmp 6144B = **94208B（37%）**，余量充足；P_OTHER @ bf16 的 preBuf 系数 8（Ratio=2 × N_temp≤3 + 乒乓 2）与 DESIGN.md §3.10 表一致。
4. **UB 预算不足的后果**（传导主线）：reservedNode/reservedSize 传入 `Tiling4ReduceOp`（libnnopbase.so 内部消费）用于收缩 basicBlock，若不预留则 PopStackBuffer 剩余空间不足 → ASCENDC_ASSERT（"no enough memory to pop"）kernel 挂死。主线注册式路径由框架自动承接，**算子侧只需照 V2 在 HandlePOther 调 GetPowerTmpBufferFactorSize 填 reservedNode/reservedSize 即可**。

## 框架接入方式结论（可复用到主线 A1-Main 迭代二）

1. **ReduceSch 模板实例化**：`ReduceSch<true, false, AR_PATTERN(11), A1R0(10), 1, LpNormReducePOtherDag<bfloat16_t, float, bfloat16_t>::OpDag>`——与 P2 穿刺同款 AR normal 全轴归约参数；bf16 DAG 实例化即 DESIGN §3.2 矩阵的 `Dag<bfloat16_t, float, bfloat16_t>`（kernel 侧真实 dtype，非 tiling 侧结构等价 half）。
2. **P_OTHER DAG** = V2 `LpNormV2POtherDag` 删尾节点（Pow1 开 1/p 根 + Maxs/epsilon 夹紧）前缀子集：`CopyIn → Cast(fp32) → Abs → Power(Var p, VAR_INDEX_1) → ReduceSumOp → Cast(out,RINT) → CopyOut`——**首个在直调环境编译并真机验证 Vec::Power 的家族 DAG**。
3. **指数下发**：`op.SetVar<float, VAR_INDEX_1>(tilingData.p)`（V2 kernel L94 同款）；**p 为运行期 tiling 字段，同一编译产物无需重编译即可承载 p=-1 与 p=4**——主线 per-dtype binary（3 条）× TemplateNum=6（1 条）即可覆盖全部 P_OTHER 输入。
4. **tiling data 手工构造**：复用 P2 穿刺已验证的 AR normal 字段集（shape=[1,R]、ubFactorR=512、basicBlock=8192、resultBlock=2048、groupR=1、outSize=1、useNddma=0、coreNum=1），新增 `t.p = pVal` 字段下发。
5. **bf16 升精度链**：`Cast<float, bfloat16_t, CAST_NONE>`（cast_none ∈ Tuple<float,bfloat16_t>）+ `Cast<bfloat16_t, float, CAST_RINT>`（cast_round_all）在 DAG 框架内可用性实测闭环；混合 dtype CopyOut（fp32 resBuf → bf16 输出跳搬）正常。

## 关键发现（含对主线/姊妹穿刺的传导价值）

1. **负 p × 含 0 元素 → +inf 的 NPU 实测闭环**（DESIGN §1.3 语义边界 / REQUIREMENTS §4.5 用户批准路径）：Power 特殊用例路径（power_3510_impl.h `ProcessSpecialCaseForPowF`）对 `a==0 && b<0` 走 `r11 = r10 ^ 0x7F800000 = +inf` 分支——**数学正确且不报错**，Σ 求和传播 +inf，CAST_RINT 后输出 bf16 +inf（0x7F80）。BF16 容差外的 inf 语义比对（同号 ±inf）由 verify 脚本特判承接。
2. **DOUBLE_FLOAT_TECH 精度表现**：全部 case（含 [10000]×20 chunks 分载二分累加）与 fp64 golden→bf16 RNE **逐位一致**——Power 的双浮点（double-float）exp/log 补偿算法 + fp32 分载二分累加的误差 ≪ bf16 ULP（2^-8 相对），主线 ST 可按 spec BF16 容差 (5e-3, 5e-3) 从严验收。
3. **host 侧 adv_api 头在 bisheng ASC 混合 TU 可用**：`adv_api/math/power_tiling.h`（含 ge::Shape 传递依赖）在 prelude 方案的单 TU host 段引入编译通过、libtiling_api.a 链接成功——扩展了迭代一 prelude 方案的适用面（host 侧 tiling API 可直接调用）。
4. **Abs 在 Power 之前的必要性**（V2 DAG 结构先例复用）：`[-2]×4 × p=-1 → 2.0` 实测通过；若无 Abs，负底数 × 非整数指数会走 NaN 分支（ProcessSpecialCaseForPowF 的 `b != floorf(b) → NaN`）。P_OTHER DAG 的 Abs 节点不可省略。
5. **Power tmpBuffer 与 framework Buffer 的关系**（见上节）：直调环境需手工保证"框架 Buffer + PopStackBuffer 需求 ≤ 248KB"；注册式主线由 Tiling4ReduceOp 自动承接——**主线 tiling 层照抄 V2 HandlePOther 的 GetPowerTmpBufferFactorSize 调用即可，无新增自由度**。

## 覆盖映射（DESIGN.md §3.5 / spec.yaml 切片）

| 验证点 | 覆盖 case |
| --- | --- |
| 任务书①（[4] all 2.0 × p=-1 → 2.0） | basic |
| 任务书②（含 0 元素 × p=-1 → +inf 不报错） | zero_elem |
| 任务书③（p=4 → Σ\|x\|^4 = 64） | p4_basic / p4_random / mixed_p4 |
| P_OTHER 负 p 幂路径（Vec::Power + SetVar） | basic / zero_elem / neg_vals / negp_random / big_r_negp |
| bf16 升 FP32 计算链 + RINT 回 cast | 全部 |
| Power tmpBuffer 预留（GetPowerTmpBufferFactorSize） | ub-budget 检查（所有 case 共用） |
| R 分载 chunk 循环 + 二分累加 × 负 p（2/20 chunks） | negp_random / p4_random / big_r_negp |
| 0 维标量输入（storage shape {1}，EnsureNotScalar 先例） | scalar_p4 |
| Abs 消负号（幂路径负值输入） | neg_vals / mixed_p4 |
| 0^正p=0 / 0^负p=inf 双语义 | mixed_p4 / zero_elem |
| determinism（bitwise_reproducible） | basic_rep / negp_random_rep + 跨进程全量 md5 |
| bf16 (5e-3, 5e-3) 混合容差 + inf 语义比对 | verify_result.py 全部 |

## 交付物

```text
probe_pother_negp_bf16/
├── CMakeLists.txt                          # ASC 直调工程（dav-3510；新增 asc/include 供 power_tiling.h）
├── run.sh                                  # 一键：编译(-j16) → gen_data → NPU 运行 → verify
├── op_kernel/
│   ├── lp_norm_reduce_probe_prelude.h      # __vector__ 直调模式 cce 环境补齐（TU 首个 include，迭代一同款）
│   ├── lp_norm_reduce_probe_tiling.h       # {ReduceOpTilingData reduceTiling; float p;}
│   ├── lp_norm_reduce_probe_dag.h          # P_OTHER DAG（V2 POtherDag 删 Pow1/Maxs 尾节点）
│   └── lp_norm_reduce_probe_kernel.asc     # ReduceSch<AR, A1R0, 内层R1> + SetVar<float, VAR_INDEX_1>
├── op_host/
│   ├── data_utils.h                        # 文件读写工具（迭代一同款）
│   └── lp_norm_reduce_probe.asc            # host main（GetPowerTmpBufferFactorSize 预留 + tiling 手工构造 + 直调）
├── scripts/
│   ├── gen_data.py                         # 9 case 输入生成（bf16 RNE 位模式，uint16 raw bin）
│   ├── golden.py                           # numpy Σ|x|^p 独立 golden（fp64 域 + bf16 RNE；0^负幂→inf）
│   └── verify_result.py                    # 混合容差验证（5e-3）+ inf 语义比对 + 确定性 bitwise 检查
└── build/                                  # 编译产物 + 输入输出（可 run.sh --skip-build 复用）
```

## 结论

P_OTHER 分支（负 p 与 p≥4 幂路径，`Vec::Power` + tmpBuffer 预留）× bfloat16 × axes=空全轴归约在 atvoss ReduceSch 框架上**编译、运行、精度（含 inf 语义）、Power tmpBuffer 预留、确定性全部通过**：负 p Σ 结果正确（[4]×2.0×p=-1 → 2.0 精确）、含 0 元素 → +inf 不报错、p=4 → Σ|x|^4 正确；框架接入方式（P_OTHER 前缀子集 DAG + SetVar 指数下发 + GetPowerTmpBufferFactorSize 预留）与 DESIGN.md §3.3/§3.4/§3.5 一致。**穿刺结论为成功，可复用到主线 A1-Main 迭代二（全 7 分支实例化矩阵）**。
