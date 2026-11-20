# probe_highperf_fp16_int32 穿刺验证结果（RESULT.md）

> 算子：fused_linear_cross_entropy_loss_grad（ops-nn-a5，分支 flceg-a5-redev）
> 穿刺任务：PLAN.md 迭代一 穿刺3 —— TilingKey(mode=highPerf, dtype=fp16, idx=int32)
> 运行环境：远程 docker 容器 w30038782（Ascend950PR_958b，DAV_3510，CANN 9.0.1 x86_64，bisheng 直调 + `--npu-arch=dav-3510`）
> 验证日期：2026-11-20
> 工程位置：`probe/probe_highperf_fp16_int32/`（Kernel 直调独立工程，不进入 ops-nn 构建体系，不污染主线）

---

## 状态：✅ 成功

**maskedTarget int32 读取策略可复用；int32 可零开销扩展为 int64 语义读取，TilingKey 8→4 收敛可行（收敛证据：同输入数据下 int32/int64 两版本输出与 U workspace 全部 bitwise 一致）。**

---

## 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| 编译（容器内 bisheng + dav-3510） | 通过 | `cmake .. && make` 零错误，`flceg_probe` 可执行文件生成 |
| NPU 运行（Ascend950PR_958b） | 通过 | 3 case × int32/int64 双跑，kernel 正常完成、无异常中断 |
| int32 精度（vs FP64 golden，容差 fp16 2^-9 / ratio 0.99 / max_abs 0.1） | 通过 | 3 case 两输出 matched_ratio 全部 = 1.000000 |
| int64 精度（收敛对照） | 通过 | 同上 |
| U 物化 GM workspace（GEMM 输入面 fp16 舍入契约） | 通过 | 3 case matched_ratio = 1.000000，max_abs ≤ 5.96e-8 |
| int32 vs int64 输出 bitwise 一致（TilingKey 收敛证据） | 通过 | inputGradOut / weightGradOut / U workspace 全部 bitwise identical |
| Design Contract 符合性 | 通过（含环境限制声明） | 见 §Design Contract 对照 |

## 关键指标

| Case | Shape（BT/V/H） | 覆盖点 | int32 inputGrad ratio / maxAbs | int32 weightGrad ratio / maxAbs | Uws maxAbs | int32 vs int64 bitwise |
|------|----------------|--------|-------------------------------|--------------------------------|------------|------------------------|
| case1 | 64 / 256 / 128 | 正常 shape（16 对齐主 case） | 1.000000 / 1.95e-3 | 1.000000 / 9.77e-4 | 5.96e-8 | True（两输出 + Uws） |
| case2 | 16 / 128 / 64 | V=128 下界（spec `V ≥ 128`） | 1.000000 / 9.77e-4 | 1.000000 / 9.77e-4 | 0 | True |
| case3 | 13 / 128 / 64 | BT 非 8 倍数位图尾块：MASK_BYTES=2、padding bit 置 1、仅读前 13 bit（spec boundary） | 1.000000 / 9.77e-4 | 1.000000 / 9.77e-4 | 0 | True |

判定标准（spec.yaml `numerical_tolerance.float16`，REQUIREMENTS §4.5）：逐元素 `|actual−golden| ≤ atol+rtol·|golden|`（atol=rtol=1.953125e-3），required_matched_ratio=0.99，max_abs_error_limit=0.1。**全部 case 实测 matched_ratio=1.000000、max_abs_error ≤ 1.953125e-3（= 2^-9，恰为容差值量级）**。

失败用例：无。

---

## int32 读取策略结论（穿刺目标）

### 结论：可复用，且支持 TilingKey 8→4 收敛

int32 maskedTarget 读取策略与 int64 **代码路径完全一致**，仅 LocalTensor 元素宽度不同：

```
GM maskedTarget[int32|TIdx] --DataCopyPad(1D, blockLen=rbe*sizeof(TIdx), 字节粒度)--> UB TQue
→ idxLocal.GetValue(li)（int32 标量读出）
→ static_cast<int64_t>(...)   ← 零开销符号扩展（标量寄存器操作，int32/int64 同一指令语义）
→ clamp(0, V-1)（int64 语义，与 spec formula 的 np.clip 对齐；上游契约保证 ∈[0,V)）
→ 行内偏移 u32[li*cb + (idx−c0)] SetValue 减 upd（one-hot 行散射减）
```

**收敛证据**（三 case 一致）：同输入数据（仅 maskedTarget dtype 不同的 int32/int64 双跑）下：
- inputGradOut [BT,H] bitwise identical
- weightGradOut [V,H] bitwise identical
- U 物化 GM workspace [BT,V] bitwise identical

即：**int32 输入零开销扩展为 int64 语义读取成立**——两 dtype 分支可统一为单一模板代码（`LocalTensor<TIdx>` + `static_cast<int64_t>`），不存在算术语义/数值差异。据此，maskedTarget dtype 不构成 TilingKey 维度（DESIGN.md §3.2 的收敛空间），**TilingKey 8→4 收敛可行**；若采纳，PLAN.md `iteration_count` 由 3 修订为 2（按 §3.2 收敛口径回方案设计评审，不自行变更）。

### targetMask uint8 位图联合逻辑（重点验证项，三 case 覆盖）

- LSB-first 解包（`(mask.GetValue(i>>3) >> (i&7)) & 1`）+ 极性（bit=0 范围内 → maskedTarget 位置减 1；bit=1 越界 → 不减）与 spec formula/REQUIREMENTS §11 一致；
- 数据覆盖：每 case 约 30% 样本越界（maskedTarget=0、bit=1）、70% 范围内随机索引（bit=0）；case3 验证 padding bit（BT≤p<alignNum 置 1）不被读取——**仅读前 BT bit**，padding 位语义无副作用；
- U 物化 matched_ratio=1.0（含所有 one-hot 减法位置），掩码极性接反/更新项缺失类缺陷未出现。

---

## 高性能模式全链验证（数据流）

穿刺 kernel（`__vector__` 单 AIV，blockNum=1）按主线段序执行 3 primitive（spec `composition`，高性能模式）：

| 段 | 主线设计 | 穿刺实现 | 验证结果 |
|----|---------|---------|---------|
| updateScale | softmaxOptional 直通 → 行广播乘 grad → one-hot 行散射减 | 一致（softmax tile 2D 搬入 TQue；`Muls` 行系数标量变体；每行 1 元素 `SetValue` 定位减，LSB-first 位图联合） | U GM workspace matched 1.0 |
| U 物化 | GM [BT,V] fp16（GEMM 输入面单次舍入） | 一致（FP32 链后整块 `Cast` 就近舍入 → 常驻 UB + 写 GM workspace；`enAtomic` 类原子归约无） | Uws bitwise 校验通过 |
| dgradGemm | U[BT,V]·weight[V,H]，K=V 完整 FP32 累加 | 一致语义（向量实现：j 外层 weight 行 TQue 搬入，i 内层 `Axpy` 累加；K 维完整、固定序、FP32 累加面） | inputGrad matched 1.0 |
| wgradGemm | U^T[V,BT]·input[BT,H]，K=BT 完整（主线 `SetTensorA(U, isTransposeA=true)` 转置表达，零物化转置） | 一致语义（U^T = U 常驻逐列标量读取，零物化转置；K 维完整固定序） | weightGrad matched 1.0 |

**GEMM 段实现说明（穿刺环境限制，非性能验收项）**：bisheng 直调环境（tikcfw 头树）下 `AscendC::MatmulImpl` 编译受阻（见 §环境实测发现 1），本穿刺 GEMM 以向量实现承载双 GEMM 的数学与数据流（FP32 累加、K 不切、单次舍入、无原子），KFC 高阶 API 的可用性验证（P-1）属主线 asc_opc/ccec 环境 POC 职责（PLAN.md 迭代一 a1_main）。**int32 读取策略/位图联合逻辑/数据流的验证结论不受 GEMM 承载方式影响**。

---

## Design Contract 对照（DESIGN.md §8）

| 约束 | 符合性 |
|------|--------|
| Programming Model ①③：物理隔离、不读 A2/3 实现 | ✅ 工程独立于 `probe/` 下，零主线文件改动；未读取本算子 A2/3 任何实现代码 |
| Programming Model ①：GEMM 段 AscendC::Matmul | ⚠️ 穿刺环境不可编译（发现 1），以向量实现等价承载数学与数据流；KFC 路线验证归主线 P-1（见 §实现说明） |
| Compute Chain ①②：高性能模式 3 primitive、P 直通、中间量不外漏（no_leak） | ✅（U GM workspace 为穿刺工程自身校验 dump，非算子输出契约） |
| Compute Chain ③：U 单一物化双 GEMM 复用、wgrad 转置零物化 | ✅（等价语义：U 常驻 + GM 物化，双 GEMM 共读同一 U） |
| Compute Chain ④：位图极性/LSB-first/仅读前 BT bit | ✅ case3 专项覆盖 |
| API Constraints ②：enAtomic 禁用 | ✅ 无原子归约（固定序串行累加） |
| API Constraints ③：plain struct tiling、禁 TILING_KEY_IS/BEGIN_TILING_DATA_DEF | ✅（直调无 GET_TILING_DATA 宏，采用 GM→stack 标量加载，api-matmul TilingHeader 模式） |
| Precision Strategy ①：FP32 累加、输出单次舍入 | ✅ U 物化 Cast 一次 + GEMM 行输出 Cast 一次；累加面全 FP32 |
| Precision Strategy ③：确定性（同配置同输出） | ✅ 单核固定序；int32/int64 跨 kernel 双跑输出 bitwise 一致（蕴含同配置重复运行确定性） |
| Precision Strategy ④：fp16 容差 | ✅ 三 case matched 1.0 / max_abs ≤ 2^-9 |
| Memory Strategy ③：workspace host 动态计算 | ✅ `wsUSize = BT×V×2B`（32B 对齐）host 计算下发 |

---

## 环境实测发现（3510 / CANN 9.0.1 / bisheng 直调环境，对主线有参考价值）

> ⚠️ 边界声明：以下为 **bisheng 直调环境（tikcpp/tikcfw 头树 + `find_package(ASC)`）** 的实测行为。主线工程使用 **asc_opc/ccec + asc 头树**（`ASCEND_CCEC_COMPILER_PATH`，仓内 950 算子先例环境），行为可能不同；其中 1 直接限制本穿刺，2-6 未在 asc_opc 环境复测。这些发现不改变主线技术路线结论，仅提示两类环境的差异风险。

1. **`AscendC::MatmulImpl` 在 bisheng 直调下编译失败**：`asc/impl/adv_api/detail/matmul/stage/compute/mmad_compute.h:75` 的 `PipeBarrier<PIPE_M>()` 违反 3510 内联 asm 约束 `the range of 1st parameter must be [4, 6]`（3510 合法 pipe 仅 MTE2/MTE3/FIX 区段）。KFC 高阶 API 路线（P-1）必须在主线 asc_opc/ccec 环境验证。host 侧 `matmul_tiling::MatmulApiTiling`（`SetShape/SetOrgShape/SetMadType/GetTiling`，链接 `tiling_api`）在 bisheng 直调下**编译通过**（spike_gemm host 验证）。
2. **手动 `SetFlag<HardEvent::MTE2_V>/WaitFlag` 后的向量读 UB 读到旧数据**（标量 `GetValue` 正常）——TQue<VECIN>（AllocTensor→DataCopyPad→EnQue→DeQue）自动事件机制正确。GM→UB 读入后需向量消费时，必须走 TQue。
3. **fp16→fp32 方向 `Cast`（vconv 读路径）系统性读到非源数据**（标量读/Muls 读同源正确；fp32→fp16 方向 Cast 正确）。混合 dtype 累加可用官方 `Axpy<float, half>`（`AxpyFmixImpl`，dst fp32 += src fp16 × scalar half）替代。
4. `PipeBarrier<PIPE_ALL>` 同样违反 asm 约束 [4,6]（模板形态在 3510 直调不可用）；`GetUserWorkspace`/`KERNEL_TASK_TYPE_DEFAULT`/`GET_TILING_DATA`/`ASCEND_IS_AIC` 均为 ops-nn 构建体系（asc/impl + ccec）机制，直调环境不可用（tiling 加载采用 GM→stack 标量循环，api-matmul TilingHeader 模式）。
5. `DataCopyExtParams` 聚合初始化 4 元素时会 tie-break 到旧版 `DataCopyParams`（uint16 单位）导致 narrowing 报错/语义错误，需 **5 元素**（rsv 显式 0）消除歧义。
6. 多个 `TBuf` InitBuffer + `Get<T>` 视图出现跨区读错；**单一大 TBuf + 手工字节偏移分区**（仓内 qbmm arch35 先例同款模式）工作正常。

---

## 复现步骤（容器内）

```bash
# 工程位于容器内 /home/w30038782/probe_int32/probe_highperf_fp16_int32/（主机目录挂载）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash run.sh            # 编译 → gen_data → NPU 运行（int32/int64 双跑）→ verify（3 case 全流程）
bash run.sh --skip-build --case 1   # 单 case 复跑
# spike_gemm/ 子工程：AscendC::MatmulImpl 直调可用性探针（编译在 mmad_compute.h 处失败，
#                        host 侧 MatmulApiTiling 编译通过；保留作为环境发现 1 的证据）
```

## 工程文件清单

```
probe/probe_highperf_fp16_int32/
├── CMakeLists.txt                    # bisheng 直调 + dav-3510（含 debug 探针编译开关）
├── run.sh                            # 一键：编译→数据→NPU 运行→验证（3 case）
├── RESULT.md                         # 本文件
├── op_kernel/
│   ├── flceg_probe_tiling.h          # plain struct tiling（禁用 BEGIN_TILING_DATA_DEF）
│   └── flceg_probe_kernel.asc        # TIdx(int32/int64) 双模板 kernel（段A U 物化 + 段B 双 GEMM；
│                                      #   内含 FLCEG_DEBUG_STEP2/3/4/5 环境探针宏块，默认关闭）
├── op_host/
│   ├── flceg_probe.asc                # host main：tiling 计算 + int32/int64 双 KernelCall + U dump
│   └── data_utils.h
├── scripts/
│   ├── gen_data.py                    # 输入生成（int32/int64 双份 maskedTarget + FP64 golden + golden U）
│   └── verify_result.py               # 混合容差判定（两输出 + Uws）+ int32/int64 bitwise 收敛对照
└── spike_gemm/                        # MatmulImpl 直调可用性探针（环境发现证据，保留）
    ├── CMakeLists.txt / op_kernel/spike_gemm_kernel.asc / op_host/spike_gemm.asc / scripts/run.py
```

## 后续动作建议（供迭代二整合参考）

1. **TilingKey 收敛评审**：将本穿刺收敛证据（bitwise 一致）提交 1.3R/设计评审，裁定 maskedTarget 统一按 int64 语义读取（int32 输入零开销扩展）→ TilingKey 8→4、iteration_count 3→2（按 DESIGN.md §3.2 收敛口径同步修订 DESIGN §7/PLAN）。
2. 迭代二整合时 int32 分支无需独立模板：统一 `LocalTensor<TIdx>` 读入 + `static_cast<int64_t>` 扩展 + int64 clamp + 行内偏移，与主线 int64 分支共用全部后续代码。
3. 主线 P-1（KFC Matmul 用法组合）在 asc_opc/ccec 环境闭合时，可复用本穿刺的 golden/gen_data 脚本与三 case 数据形态做交叉验证。
