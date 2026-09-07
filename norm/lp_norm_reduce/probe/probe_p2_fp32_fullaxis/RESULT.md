# probe_p2_fp32_fullaxis 穿刺验证结果

**状态**: ✅通过

## 任务信息

| 项 | 内容 |
| --- | --- |
| 任务 | probe_p2_fp32_fullaxis（迭代一穿刺1，与 A1-Main 主线并行） |
| TilingKey | P2（TemplateNum=2，Σx² 平方和分支，编号照抄 V2） |
| Dtype | float32（x ≡ y，全程 FP32，Cast<float,float> 同型 NoOp 由 DAG 消除） |
| 归约场景 | axes=空 → 全轴归约（合轴后 A0=1、R=totalNum → AR normal，DESIGN.md §3.5 全轴场景映射） |
| Memory Strategy | double_buffer（atvoss ReduceSch 内建乒乓双缓冲：PRE_MTE2_NUM_TOTAL×2，UB 由框架统一规划） |
| 运行环境 | 本机 Ascend950PR 真机（NPU 0，/dev/davinci6），CANN cann-9.2.0 |

## 验证摘要

| 验证项 | 结果 | 详情 |
| --- | --- | --- |
| 编译 | ✅通过 | bisheng ASC（`__vector__` 直调）+ atvoss ReduceSch 框架完整编译，`--npu-arch=dav-3510` |
| NPU 运行 | ✅通过 | 9/9 case 全部通过（FP32 atol=rtol=1e-4 混合容差，golden=numpy Σx² 独立实现） |
| 确定性 | ✅通过 | 同输入连续 2 次运行输出 bitwise 一致（spec determinism.bitwise_reproducible 锚定） |
| Design Contract 合规 | ✅通过 | DAG 无 Sqrt/无 Maxs；tiling data `{ReduceOpTilingData reduceTiling; float p;}` 无 epsilon/recp；不做 ChechReduceAxisIsOne→P1 捷径；仅 950 |

## 关键指标（精度明细）

| case | shape | R chunks | actual | golden | abs_err | 结果 |
| --- | --- | --- | --- | --- | --- | --- |
| basic（锚定） | [2,3] all 2.0 | 1 | 24.0 | 24.0 | 0 | PASS |
| 3d | [7,5,3] 随机 | 1 | 160.04486083984375 | 同左 | 0 | PASS |
| big_r | [10000] 随机 | 20 | 30206.388671875 | 同左 | 0 | PASS |
| 4d | [2,3,4,5] 随机 | 1 | 91.92268371582031 | 91.92269134521484 | 7.629e-06 | PASS |
| scalar | [] 0 维 3.5（storage {1}） | 1 | 12.25 | 12.25 | 0 | PASS |
| zero | [4] 全零 | 1 | 0.0 | 0.0 | 0 | PASS |
| neg | [2,2] [-3,3,-4,4] | 1 | 50.0 | 50.0 | 0 | PASS |
| r8193 | [8193] 随机 | 17 | 11034.185546875 | 同左 | 0 | PASS |
| r100k | [100000] 随机 | 196 | 33343.06640625 | 同左 | 0 | PASS |

max_abs_error = 7.629e-06（fp32 舍入量级）≪ 1e-3 上限；matched_ratio = 1.0。

## 框架接入方式结论（可复用到主线）

1. **ReduceSch 模板实例化**：`ReduceSch<true, false, AR_PATTERN(11), A1R0(10), 1, LpNormReduceP2Dag<float,float,float>::OpDag>`
   —— 全轴归约合轴后 A0=1 → AR normal（LoopARCount=10：跨核 A 切 1 层、R 跨核 0 层）；
   LoopInnerARCount=1（核内 R 按 ubFactorR 分块 → LinearComputeR 分载 chunk 循环 + UpdateCache 二分折叠）。
2. **P2 DAG** = V2 `LpNormV2P2Dag` 删尾节点（Sqrt + Maxs/epsilon）前缀子集：
   `CopyIn → Cast(fp32) → Mul(x,x) → ReduceSumOp → Cast(out,RINT) → CopyOut`，fp32 下 Cast 同型 NoOp 自动消除。
3. **tiling data 手工构造**（AR normal 全轴归约字段语义，kernel 侧白盒推导）：
   `shape=[A0=1, R=totalNum]`、`stride=[totalNum, 1]`、`ubFactorA=1`、`ubFactorR=512`、
   `factorRCntPerCore = CeilDiv(R, ubFactorR)`（rCount → bisectionPos/tail/cacheCount）、
   `basicBlock=8192B`、`resultBlock=2048B`、`groupR=1`、`outSize=1`、`useNddma=0`、`coreNum=1`。
4. **Empty 填充值**：`Process(0.0f)`（sum 单位元，DESIGN.md §3.5 步骤 5）。

## 关键发现（含对姊妹穿刺/主线的传导价值）

1. **bisheng ASC（`__vector__` 直调）模式的 atvoss 编译方案**（本穿刺突破点）：
   - `__vector__` 生成 `.AIV_Kernel_Type_<fn>` 标记（链接器推导 kernel 类型必需；纯 `__aicore__` 会挂
     "auto derivate failed"）；
   - `__vector__` 模式不定义 `__CCE_AICORE__`（atvoss 头 `#ifdef` 依赖的 Shape/ReduceSchLoopInfo 等类型会缺失）——
     手动定义为**版本号宏**（值 ≥210 才展开 PIPE_FIX/ROUND 完整分支；值 1 会走 V100/V200 老分支反而缺失）；
   - `__NPU_ARCH__` **不可**手动定义（破坏 kernel_event.h 分支），其缺失导致 kernel_macros.h 的
     `MicroAPI = Reg` alias 不生成——在 kernel_operator.h 之后手动补齐；
   - 以上补齐（`op_kernel/lp_norm_reduce_probe_prelude.h`）**必须是 TU 的第一个 include**——
     atvoss 头的 include guard 在宏未定义时被消耗后，类型块永久跳过（host .asc 先 include tiling.h
     再 include kernel.asc 的顺序会触发此问题）。
   - **姊妹穿刺 probe_p2_fp16_inner_axis 当前编译失败与本案同根因**（其工程未含 prelude），
     直接套用本 prelude 方案即可修复。
2. **单核 normal 路径的 cache 层边界**（直调 tiling 构造需遵守）：
   `cacheCount × CeilAlign(ubFactorR, VL_ELEMS) × sizeof(T) ≤ CACHE_BUF_SIZE(16KB)`。
   ubFactorR=512（层距 2KB）时 cacheCount ≤ 8 → 单核 R 上限 ≈ 130K 元素（196 chunks 时 cacheCount=8 恰在边界，实测正确）；
   更大 R 需框架 group 两阶段（R 跨核 + workspace 合并，LoopARCount 个位 > 0 如 A1R2）——注册式下由
   libnnopbase.so 的 DoReduceTiling 自动决策，主线无需手工处理；本穿刺范围（正常 shape + 100K 量级）已覆盖。
3. **run.sh 环境注意**：本机默认 `ASCEND_HOME_PATH` 指向系统 cann-9.1.0（其 atvoss ReduceSch 模板签名不含
   batchInvariant，编译必失败）——脚本需无条件 source 任务指定 CANN（`Ascend/cann/set_env.sh`）。

## 覆盖映射（DESIGN.md §3.5 / spec.yaml 切片）

| 验证点 | 覆盖 case |
| --- | --- |
| 任务书锚定（[2,3] all 2.0 → 24.0） | basic |
| 非常规 shape 随机数据 golden 对比 | 3d / 4d / big_r / r8193 / r100k |
| R 分载 chunk 循环 + 二分累加（20/17/196 chunks，含 bisectionTail 尾部配对） | big_r / r8193 / r100k |
| 0 维标量输入（storage shape {1}，EnsureNotScalar 先例） | scalar |
| zero_input_zero_output 不变量 | zero |
| 平方消负号（Σx² 对符号不敏感） | neg |
| fp32 全程精度（无升/降精度 cast） | 全部（4d 的 7.6e-06 为 fp32 舍入量级） |

## 交付物

```text
probe_p2_fp32_fullaxis/
├── CMakeLists.txt                          # ASC 直调工程（dav-3510，atvoss include 路径）
├── run.sh                                  # 一键：编译(-j16) → gen_data → NPU 运行 → verify
├── op_kernel/
│   ├── lp_norm_reduce_probe_prelude.h      # __vector__ 直调模式 cce 环境补齐（TU 首个 include）
│   ├── lp_norm_reduce_probe_tiling.h       # {ReduceOpTilingData reduceTiling; float p;}
│   ├── lp_norm_reduce_probe_dag.h          # P2 DAG（V2 P2Dag 删 Sqrt/Maxs 尾节点）
│   └── lp_norm_reduce_probe_kernel.asc     # ReduceSch<AR, A1R0, 内层R1> kernel 入口
├── op_host/
│   ├── data_utils.h                        # 文件读写工具
│   └── lp_norm_reduce_probe.asc            # host main（tiling 手工构造 + <<<1, nullptr, stream>>> 直调）
├── scripts/
│   ├── gen_data.py                         # 9 case 输入生成（fp32 raw bin）
│   ├── golden.py                           # numpy Σx² 独立 golden（单文件模式）
│   └── verify_result.py                    # 混合容差验证（atol=rtol=1e-4，锚定精确值 + 随机 golden）
└── build/                                  # 编译产物 + 输入输出（可 run.sh --skip-build 复用）
```

## 结论

P2 分支（Σx²）× float32 × axes=空全轴归约在 atvoss ReduceSch 框架上**编译、运行、精度、确定性全部通过**，
框架接入方式（ReduceSch 模板参数 + tiling data 构造 + P2 前缀子集 DAG）与 DESIGN.md §3.3/§3.5 一致，
**穿刺结论为成功，可复用到主线 A1-Main 与姊妹穿刺**。
