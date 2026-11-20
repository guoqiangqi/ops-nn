# probe_memsave_fp16_int64 — 穿刺验证结果（RESULT.md）

| 项 | 内容 |
|---|---|
| 任务 | 省显存模式 prologue 模板穿刺（PLAN.md 迭代一 · 穿刺1） |
| TilingKey | TilingKey(mode=memSave, dtype=fp16, idx=int64) |
| 穿刺目标 | 省显存模式 prologue（fwdGemm 分块产出 + max-shift Exp + Div 归一化重建 P）可复用或形成风险结论 |
| 验证场景 | 省显存模式正常 shape + BT=13 位图尾块（仅读前 BT 个 bit） |
| 运行环境 | **NPU**（docker 容器 w30038782，Ascend950PR_958b，CANN 9.0.1，x86_64，AIC=32/AIV=64 实测查询） |
| 验证时间 | 2026-11-20 |

## 状态：✅ 成功（可复用到主线）

## 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| 编译（容器内，--npu-arch=dav-3510） | ✅通过 | 3 kernel TU（cube×2 + vector×1）+ host main；bisheng ASC 语言直调编译，无告警错误 |
| NPU 运行（两 case 实际执行） | ✅通过 | 3 段 kernel 直调全部在 NPU 完成并回读输出；无卡死/崩溃/超时 |
| 精度比对（inputGradOut） | ✅通过 | case1: ratio=1.000000(16384/16384), max_abs=4.88e-4；case2: ratio=1.000000(832/832), max_abs=4.88e-4 |
| 精度比对（weightGradOut） | ✅通过 | case1: ratio=1.000000(32768/32768), max_abs=9.77e-4；case2: ratio=1.000000(8192/8192), max_abs=2.44e-4 |
| 同配置双跑确定性 | ✅通过 | 两 case 双跑输出 bitwise 一致（cmp 校验通过） |

**精度判据**（spec.yaml `numerical_tolerance.per_dtype.float16`）：rtol=atol=1.953125e-3（2^-9）、
required_matched_ratio=0.99、max_abs_error_limit=0.1 —— 全部 4 项输出 matched_ratio=100%（超 0.99 要求），
max_abs_error ≈ 2^-12~2^-11 量级（输出 fp16 单次舍入的量化误差水平，比 0.1 上限低两个数量级以上）。

## 关键指标

- **用例**：
  - case1 正常 shape：BT=128, V=256, H=128（46/128 样本越界掩码、82 样本 one-hot 减 1 双路径覆盖）
  - case2 BT=13 位图尾块：V=128, H=64（maskBytes=2、尾部 padding bit 置 1；9/13 越界、4/13 one-hot 减 1；wgrad K=btPad=16 补零路径）
- **分段耗时**（小 shape，launch 开销主导，仅作参考）：fwdGemm ≈ 0.58~0.64ms；Vector 链 ≈ 0.42ms；双反向 GEMM ≈ 0.39ms
- **tiling 实测**（`MatmulApiTiling` + 强制覆写后）：fwd M 块切分 singleCoreM=128/16；wgrad 单块（256×128×128 / 128×64×16）；vector rb=16、cb=V（8 对齐）
- **golden**：NumPy FP64 按 spec formula（省显存 canonical）计算，P 严格使用给定的 fp32 logitsMax/sumExp（模拟上游 all-reduce 结果）

## 已验证的 API 组合与数值约束（对主线 P-1 POC 的证据贡献）

| 类别 | 结论 |
|---|---|
| `AscendC::Matmul`（MatmulImpl，DAV_3510 KFC 路径）用法组合 | **可用**：`SetSubBlockIdx(0) → Init(&TCubeTiling, &pipe) → SetSingleShape → SetTensorA/B → IterateAll(gm, enAtomic=0) → End`，cube kernel 直调编译+运行通过（含 M 尾块 `SetSingleShape`） |
| fwd GEMM C=FP32 直写 GM workspace | **支持**：A/B=fp16、C=fp32 组合（`MatmulType<GM,ND,half> × <GM,ND,half,transB=true> × <GM,ND,float>`）结果正确——省显存模式 logits FP32 精度面成立（AP-007 前提） |
| `SetTensorB(weight, isTransposeB=true)` 表达 weight^T | **可用**（fwd 正确性隐含验证） |
| `SetTensorA(U, isTransposeA=true)` 表达 wgrad 的 U^T | **可用**：物理 U[btPad,V] 上表达逻辑 [V,btPad]，零物化转置，wgrad 输出 100% matched |
| transB=true 时 N 维不切的布局假设 | 穿刺按"N 不切"实现并验证通过；**N 列切片（跨列分块）的物理布局语义未验证**，留主线 P-1/ST |
| transA=true 时 M 维不切的布局假设 | 同上（wgrad 单块验证通过；M 列切片留主线） |
| MemBase 兼容 Vector API | **可用**：`Subs/Exp/Divs/Muls`（行系数标量变体族）、`Cast(CAST_RINT)`、`Duplicate` 未用、`DataCopyPad`（2D strided + 1D 字节粒度）、`LocalTensor::GetValue/SetValue`（1 元素定位写结构性例外） |
| one-hot 行散射减（LSB-first 位图 + maskedTarget clamp） | **正确**：bit=0 减 1 / bit=1 不减双路径覆盖；BT=13 尾块 padding bit 置 1 不被读取（仅前 BT bit） |
| max-shift 数值稳定（AP-004） | **正确**：exp 前减**给定的**全局行 max（禁止本地重算），P 行和≈1.0、exp ∈ (0,1]；除**给定的**全局 sumExp |
| U 舍入物化（FP32→FP16 中间舍入，已申报偏离） | **容差内承接**：4 项输出 max_abs ≤ 9.77e-4，混合容差充分覆盖 |
| 确定性（enAtomic=0、K 不跨核、固定序累加） | 同配置双跑 bitwise 一致 ✓ |
| host 侧 `MatmulApiTiling`（直调环境） | **可用**：`PlatformAscendCManager::GetInstance(nullptr)` 运行期平台查询成功（无需硬编码平台参数），`SetShape/SetOrgShape/SetAType/SetBType/SetCType/SetBias/SetMadType + GetTiling` 后强制覆写 M/N/Ka/Kb |
| 多 kernel 段间 host 流同步（fwd→vector→bwd） | **可用**：跨 kernel GM workspace 传递（aclrtSynchronizeStream 屏障）在本直调工程未见数据陈旧问题 |

## 穿刺简化项（与 DESIGN.md 最终形态的差异，复用时的边界）

1. **多 kernel 直调替代单 kernel 三段编排**：本穿刺用 3 次独立 kernel launch（cube/vector/cube）+ host 流同步衔接；
   DESIGN.md 最终形态为单 kernel 入口内部三段编排 + KFC/CrossCore 段间同步（P-3 POC 范围，主线并行验证中）。
   复用建议：本穿刺的 3 段实现逻辑（GEMM 块循环 / vector tile 循环 / 数值链）可直接搬入主线三段实现头文件；
   段间同步原语需按主线 P-3 结论接入。
2. **不物化全量 logits 的 BT-tile 流水未实现**：本穿刺 fwdGemm 一次物化全量 [btPad,V] logits（小 shape 下 ≈128KB）。
   双缓冲槽布局（2×[R,V] FP32）与 stripe 级 AIC→AIV 计数式握手属主线实现项；本穿刺验证了 fwd 的 M 块分片产出
   与 vector 段按 [rb,cb] tile 消费的数学正确性，slot 双缓冲仅为内存布局差异、无数值风险。
3. **GEMM 切分简化**：transB 的 N 切分 / transA 的 M 切分（物理列切片语义）未验证，穿刺按不切实现；
   fwd/dgrad 的 M 切分已验证。非 16 对齐维（BT=13）经 btPad=16 补零 + U workspace 清零 + input 补零行三件套
   保证 wgrad K 维补零项贡献恒 0 —— **K 维补零路径本身即为 DESIGN 的非对齐处理候选方案之一，已验证可行**；
   `SetSingleShape` 尾块路径仅验证了 16 对齐尾块。
4. **vecGrid 仅用 8/1 个 AIV**（tile 数限制），核间负载均衡与 tile 扩满为性能迭代项。

## 工程结构

```
probe_memsave_fp16_int64/
├── CMakeLists.txt                      # 直调构建（ASC 语言，--npu-arch=dav-3510）
├── run_container.sh                     # 容器内 build→gen→run→verify 一键流程
├── deploy_and_run.sh                    # 本地→远程容器部署执行封装（npu_ssh 通道）
├── op_kernel/
│   ├── flceg_memsave_tiling.h          # host/kernel 共享 plain struct tiling（含 3×TCubeTiling）
│   ├── flceg_fwd_gemm_kernel.asc       # 段1：fwdGemm（C=FP32 直写 workspace，__cube__）
│   ├── flceg_vector_kernel.asc          # 段2：softmax 重建+更新链+U 物化（__vector__）
│   └── flceg_bwd_gemm_kernel.asc       # 段3：dgrad+wgrad 双 GEMM（__cube__）
├── op_host/
│   ├── flceg_memsave_probe_host.cpp    # main：MatmulApiTiling×3 + 3 段 launch + 数据搬运
│   └── data_utils.h
├── scripts/
│   ├── gen_data.py                     # 数据生成 + FP64 golden（spec formula）
│   └── verify_result.py               # 混合容差判定（fp16 2^-9 / 0.99 / 0.1）
└── logs/run_npu.log                    # 本次 NPU 运行完整日志
```

**复现**（远程）：`bash deploy_and_run.sh all`（自动打包上传 → 容器内 `bash run_container.sh all`）
