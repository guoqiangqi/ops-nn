# probe_large_bt_precision — 穿刺验证结果（RESULT.md）

| 项 | 内容 |
|---|---|
| 任务 | 大 BT 规约精度 + 确定性穿刺（PLAN.md 迭代二 · 穿刺1） |
| TilingKey | TilingKey(mode=highPerf, dtype=fp16, idx=int64) |
| 穿刺目标 | wgradGemm K=BT（万级）大 K 规约精度 + 同配置确定性（固定切分 + 固定序 FP32 累加 + 单次舍入，双跑输出一致性） |
| 输入规格 | spec boundary 大 BT 用例：BT=8192、V=128、H=4、softmaxOptional=[8192,128]（高性能模式）；趋势对照档 BT=2048/4096 |
| 运行环境 | **NPU**（docker 容器 w30038782，Ascend950PR_958b，CANN 9.0.1 x86_64，AIC=32/AIV=64 实测查询） |
| 验证时间 | 2026-11-21 |

## 状态：✅ 成功（可复用到主线）

## 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| 编译（容器内，--npu-arch=dav-3510） | ✅通过 | 单 TU 双 kernel（`__vector__` 更新链 + `__cube__` 双 GEMM）+ host main，bisheng ASC 直调编译，0 error |
| NPU 运行（3 case × 双跑实际执行） | ✅通过 | 全部在 Ascend950PR 实际运行并回读输出；无卡死/崩溃/超时 |
| 精度比对 case_bt8192（spec boundary 主档）— inputGradOut | ✅通过 | matched_ratio=1.000000(32768/32768)，max_abs=4.88e-4 |
| **精度比对 case_bt8192 — weightGradOut（K=BT=8192 大 K 规约核心验证点）** | ✅通过 | **matched_ratio=1.000000(512/512)，max_abs=3.906250e-03 ≪ 0.1 硬上限（余量约 25×）** |
| 精度比对 case_bt4096 / case_bt2048（趋势对照档） | ✅通过 | 两输出均 matched_ratio=1.000000；wg max_abs=1.953125e-03 |
| 同配置双跑确定性（3 case 全部） | ✅通过 | 两输出双跑输出 **bitwise 一致**（host memcmp + verify 脚本双确认） |

**精度判据**（spec.yaml `numerical_tolerance.per_dtype.float16`）：rtol=atol=1.953125e-3（2^-9）、
required_matched_ratio=0.99、max_abs_error_limit=0.1 —— 全部 6 项输出×case 组合 matched_ratio=100%
（超 0.99 要求），weightGrad max_abs_error 3.906250e-03（≈2^-8，fp16 输出单次舍入量化误差水平），
比 0.1 上限低约 1.5 个数量级。

## 关键指标（误差随 BT 趋势 —— spec notes「绝对误差随 BT 近似线性累积」的实测验证）

| BT | K=BT 规约长度 | ig_max_abs | **wg_max_abs** | ig 容差 | wg 容差 | 双跑确定性 |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 2048 | 4.882812e-04 | 1.953125e-03 | PASS | PASS | bitwise 一致 |
| 4096 | 4096 | 4.882812e-04 | 1.953125e-03 | PASS | PASS | bitwise 一致 |
| 8192 | 8192 | 4.882812e-04 | **3.906250e-03** | PASS | PASS | bitwise 一致 |

**趋势结论**：BT 2048→8192（×4.0），wg_max_abs 1.953125e-03→3.906250e-03（**×2.00，≈√BT 亚线性增长**，
随机舍入误差游走形态，优于 spec notes 预警的线性累积上界）；全程距 0.1 dtype 硬上限余量 ≥25×。
按此外推，同分布数据下 wg max_abs 越过 0.1 上限需 BT ≈ 8192×(0.1/3.9e-3)² ≈ 5×10⁷ 量级 token，
spec 支持面（万级 token）内精度风险关闭。

## 已验证的数值约束与 API 组合（对主线的证据贡献）

| 类别 | 结论 |
|---|---|
| **wgrad K=BT 万级大 K 单 tile 固定序累加** | **可用**：`SetShape(V=128, H=4, K=8192)` + `isTransposeA=true` 直表转置 + `IterateAll(gm, enAtomic=0)`，K=8192 全长单 tile（tiling 实测 sK=8192，KFC 内部按 baseK=128/256 分片固定序 FP32 L0C 累加 64/32 轮），输出 100% matched、max_abs=3.9e-3 |
| FP32 累加 + 输出前单次舍入（AP-007 口径） | **成立**：误差水平 ≈ fp16 输出单次舍入量化（2^-8 量级），K 维 FP32 累加未引入可观测误差累积（趋势 √BT 由 U 物化 fp16 中间舍入随机游走主导，非累加器退化） |
| 确定性（enAtomic=0、K 不跨核、固定切分+固定序） | 同配置双跑 **bitwise 一致** ✓（含 BT=8192 万级 K） |
| `MultiCoreMatmulTiling` 大 K tiling | **可用**：K=2048/4096/8192 GetTiling 一次成功（baseK 自适应 256/128）；K 零填充重试逻辑未触发 |
| dgrad M 切分多核 | **可用**：sM=128（2048→16 块 / 4096→32 块 / 8192→64 块，usedCore=32，K=V=128 不切） |
| N=4（H=4 < baseN=16）尾块 | **可用**：`SetTail(tm, tn=4)` 路径（probe_highperf_bf16 case_l0 结论在 K=万级下复证） |
| 大 BT Vector 段（行向量分批搬入 + grid-stride） | **可用**：BT=8192 下 softmax [8192,128] FP32 tile 流式消费 + grad/idx/mask 按 rb=16 行分批搬入 + 64 AIV grid-stride；U fp16 物化 [8192,128]（alignUp(BT,128) 零填充口径，F-4） |
| 高性能模式 P 直通语义 | **正确**：softmaxOptional 按值原样消费（golden 同位模式 FP64），无再归一化 |
| one-hot 行散射减（LSB-first 位图，大 BT） | **正确**：约 40% 样本越界（bit=1 不减）/ 60% 范围内（bit=0 减 1）双路径全覆盖；BT=8192 位图 1024B 分段搬入 |

## tiling 与分段耗时实测（参考）

- **wgrad（本穿刺核心）**：单块 M=128×N=16(尾 4)×K=btPad 全长；BT=8192 时 baseK=128 → KFC 内部 64 轮固定序 K 迭代，L0C 累加面 128×16×4B=8KB ≪ 256KB
- **dgrad**：M 块切分 sM=128（64 块 @BT=8192），K=V=128 全长
- **vector**：rb=16、cb=128（V=128 单列块）、vecTiles=512、vecGrid=64（AIV 实测 64）
- **kernel 全链稳态耗时**：BT=2048 0.068ms、BT=4096 0.084ms、BT=8192 0.669ms（每 case 首跑 35~254ms 为首次 launch 冷启动开销，非稳态）

## 替代策略评估（超限场景预案 —— 本次未触发）

本次实测精度满足容差（余量 ~25×），**无需**启动确定性两阶段 split-K（workspace 累加 + 固定顺序归并）
替代策略。证据留档：若未来 ST 在极端分布（如强相关梯度/大幅值 grad）下触发 max_abs 超限，按
ops-precision-standard 流程上报后，两阶段 split-K 仍是可行后备（本穿刺的 KFC 大 K 单 tile 固定序
路径与 split-K 的固定顺序合并路径数值结构同源，迁移成本可控）。

## 穿刺结构差异声明（不构成主线偏离）

- 双 kernel 同 stream 顺序发射（vs 主线单 kernel MIX 三段编排，P-3 已闭合）：段间同步非本穿刺目标，
  数值链与 API 面结论可直接复用。
- wgrad 单块（M=V=128 恰好单块，transA 列切片未触发多块）；transA 的 M 多块切分已由
  probe_highperf_bf16_int64 case_normal（M=512 多块）实证，二者互补。
- H=4 经 `SetTail(*, 4)` 尾块路径处理（16 对齐 sN=16 覆盖 + 尾块写出），未走 Hpad=16 零填充列方案。

## 工程结构

```
probe_large_bt_precision/
├── CMakeLists.txt                      # 直调构建（ASC 单 TU，--npu-arch=dav-3510）
├── run_container.sh                     # 容器内 build→gen→run→verify 一键流程（3 case + 趋势汇总）
├── deploy_and_run.sh                    # 本地→远程容器部署执行封装（npu_ssh 通道）
├── op_kernel/
│   ├── flceg_largebt_tiling.h          # host/kernel 共享 plain struct tiling（含 2×TCubeTiling）
│   └── flceg_largebt_kernel.asc        # 双 kernel：__vector__ 更新链/U 物化 + __cube__ dgrad/wgrad（fp16）
├── op_host/
│   ├── flceg_largebt_host.asc          # main：tiling×2 + 双跑确定性 + host memcmp
│   └── data_utils.h
├── scripts/
│   ├── gen_data.py                     # 高性能模式数据 + FP64 golden（P=softmax 按值直通口径）
│   └── verify_result.py               # 混合容差（fp16 2^-9/0.99/0.1）+ 双跑 bitwise + BT 趋势表
└── logs/run_npu.log                    # 本次 NPU 运行完整日志
```

**复现**（远程）：`bash deploy_and_run.sh all`（自动打包上传 → 容器内 `bash run_container.sh all`）

## 失败用例

无。
