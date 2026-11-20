# RESULT.md — probe_highperf_bf16_int64 穿刺结果（迭代一 / 穿刺2）

- **TilingKey**：`TilingKey(mode=highPerf, dtype=bf16, idx=int64)`（DESIGN §3.2 键值 = 2）
- **穿刺目标**：bf16 全链（Matmul 模板实例化 / FP32 累加 / 输出单次舍入）可复用或形成风险结论
- **运行环境**：A5 NPU（远程容器 w30038782，Ascend950PR_958b，CANN 9.0.1 x86_64）——**实际 NPU 运行**
- **日期**：2026-11-20

## 状态：✅ 成功（可复用到主线）

**验证摘要**:

| 验证项 | 结果 | 详情 |
| --- | --- | --- |
| 容器内编译 | ✅ 通过 | `--npu-arch=dav-3510`，0 error / 0 warning；`__vector__` + `__cube__` 双 kernel 直调工程 |
| NPU 运行 | ✅ 通过 | 3 用例全部实际运行于 Ascend950PR（32 AIC 核），无 fault/无 hang |
| case_normal 精度（BT=64,V=512,H=256） | ✅ 通过 | 两输出 matched_ratio=1.000000，max_abs=1.08e-2 |
| case_l0 精度（BT=8,V=128,H=4，主线 L0 shape） | ✅ 通过 | 两输出 matched_ratio=1.000000，max_abs=3.1e-3 |
| case_bt1 精度（BT=1 单 token） | ✅ 通过 | 两输出 matched_ratio=1.000000，max_abs=5.1e-3 |
| 确定性双跑抽查（normal + bt1） | ✅ 通过 | 同配置双跑输出 bit 级一致（md5 相同） |
| RESULT.md 生成 | ✅ | 本文件 |
| Design Contract 合规 | ✅ | 见下节逐条核对 |

**关键指标**（bf16 容差：rtol=atol=2^-6=1.5625e-2，required_matched_ratio=0.99，max_abs_error_limit=1.0；两输出均须通过）:

| case | 输出 | matched_ratio | max_abs_error | 判定 |
| --- | --- | --- | --- | --- |
| normal | inputGradOut [64,256] | 1.000000 | 1.075532e-02 | PASS |
| normal | weightGradOut [512,256] | 1.000000 | 1.024056e-02 | PASS |
| l0 | inputGradOut [8,4] | 1.000000 | 3.083381e-03 | PASS |
| l0 | weightGradOut [128,4] | 1.000000 | 1.917980e-03 | PASS |
| bt1 | inputGradOut [1,4] | 1.000000 | 3.189431e-03 | PASS |
| bt1 | weightGradOut [128,4] | 1.000000 | 5.093604e-03 | PASS |

## 结论：bf16 全链可复用（含 8 项关键 API 实证）

高性能模式 bf16 × int64 全链在 DAV_3510 KFC 路径实测成立：

1. **`AscendC::Matmul` bf16 模板实例化可用**（P-1 bf16 维度证据）：`Matmul<MatmulType<GM,ND,bf16,trans>, ...>` → 默认路由 MatmulImpl（纯 `__global__ __cube__` kernel + `REGIST_MATMUL_OBJ`，无 SPLIT_CORE 宏组合）；`IterateAll(gm, /*enAtomic=*/0)` + `SetTail` + `End` 全链可用。
2. **FP32 累加 + 输出单次舍入成立**：bf16 操作数 → L0C FP32 累加 → fixpipe 单次舍入直出 bf16；误差形态与 bf16 单次舍入（~2^-8 相对）一致，全部用例 matched_ratio=100%，远优于 2^-6 容差。
3. **wgrad 转置表达成立**：`MatmulType<..., IS_TRANS=true>` 模板参数与 `SetTensorA(gm, true)` 严格一致（api-matmul 转置一致性），`U^T·input` 免物化转置，K=BT 全量单核固定序累加。
4. **U bf16 物化双 GEMM 复用成立**：更新链（Muls 行广播乘 + one-hot 散射减 + Cast(CAST_RINT)）→ U [BT,V] bf16 GM 单一物化，dgrad/wgrad 共读。
5. **确定性结构成立**：K 维不跨核切分 + enAtomic=0，同配置双跑 bit 级一致。
6. **`Muls` 标量变体 / `Cast(CAST_RINT)` / `GetValue/SetValue`（int64/uint8/float）/ 2D `DataCopyPad` 全部实测可用**（DESIGN §3.6 待验证项的 bf16 维度实证，回填主线）。
7. **双 Matmul 对象同核共存可用**：dgrad + wgrad 两对象一次 `REGIST_MATMUL_OBJ` 链式注册（depthA1/depthB1=1 保守 L1 配置）。
8. **小 shape 支持面**（主线 ST 直接相关）：`GetTiling` 接受 M=1/N=4/K=1 极端 shape；`SetTail` 处理 M/N 尾块（M=8/1、N=4）实测正确。

## 关键发现与建议（主线整合必读）

| # | 发现 | 主线建议 |
| --- | --- | --- |
| F-1 | `bfloat16_t` 是**全局 typedef**（`__clang_cce_types.h`），不是 `AscendC::bfloat16_t` | 主线 arch35 kernel 用 `bfloat16_t` 裸名 |
| F-2 | `TBuf` 位置枚举为 `TPosition::VECCALC`（无 `VECCCALA`） | 主线 U 计算缓冲按 VECCALC 声明 |
| F-3 | GM→UB `DataCopyPad` 第 4 参在 3510 必须为 `DataCopyPadExtParams<T>`（`DataCopyPadParams` 无法匹配 Ext 重载）；`DataCopyExtParams` 为 5 参构造（count, len, srcStride, dstStride, rsv） | 主线 §3.6「GM↔UB 搬运」行按此口径 |
| F-4 | **小 K（wgrad K=BT<baseK）**：GetTiling 直接成功（不触发失败），但 Matmul 按 baseK=16 粒度读取 K 片，越界部分读零填充行 → 数学等价。本穿刺以 `paddedBt=alignUp(BT,128)` 零填充 U/input 承接 | 主线 U workspace 与 input GM 输入的行数须按 ≥ baseK 覆盖范围零填充（建议 alignUp(BT, 128)），或对 BT<16 用例单独核算；**BT=1（K=1）实测通过** |
| F-5 | 小 M（dgrad M=BT=1/8 < singleCoreM=16）经 `SetTail(tm,tn)` 正确处理；M 尾块 A 侧读零填充行无害 | 主线 BT<16 用例走 SetTail + U 零填充（与 F-4 同一缓冲策略） |
| F-6 | `GetLibApiWorkSpaceSize()` = 16MB（Ascend950PR_958b 实测）；直调下系统工作空间由调用方分配并经 kernel `workspace` 参数传入（默认路径 REGIST 不消费，主线 registry 形态由框架管理） | 主线 GetWorkspaceSize 预算纳入系统工作空间口径（框架路径自动，自管路径需显式） |
| F-7 | AIC 核数运行期实测 32（958b Server 形态），符合"禁硬编码"约束 | 主线核数动态获取口径维持 |
| F-8 | 穿刺直调采用**双 kernel 同 stream 顺序发射**承载段间依赖（vector 更新链 → cube 双 GEMM）；主线单 kernel MIX 编排（P-3）不在本穿刺范围 | bf16 数值链与 API 面证据可直接复用；段间同步机制（CrossCore/SyncAll/softsync）由 A1-Main POC 闭合 |

## Design Contract 合规核对（逐条）

| 约束类别 | 合规情况 |
| --- | --- |
| Programming Model ①②③④ | ✅ GEMM=AscendC::Matmul（KFC→MatmulImpl）/ Vector=MemBase 兼容（Muls/Cast/DataCopy/GetValue）；未引入 Blaze/tensor_api；未用 MMAD 后备路线；工程独立于 probe/ 目录，零触碰主线 A2/3 文件（含未读取） |
| Compute Chain ①②③④ | ✅ 高性能模式 3 primitive（updateScale→dgradGemm→wgradGemm）按序执行；P=softmaxOptional 按值直通（无再归一化）；U 单一物化 [BT,V] bf16 双 GEMM 共读，wgrad isTransposeA=true 免转置物化；掩码极性 bit=1 越界不减 / bit=0 减 1、LSB-first 仅读前 BT bit（bt1 用例 padding bit 不读已实证） |
| API Constraints ①②③④ | ✅ 本穿刺即 P-1 相关 API 的 bf16 维度实证（结论 6 项回填 §3.7）；enAtomic=0；无 TILING_KEY_IS/BEGIN_TILING_DATA_DEF（自研 tiling plain struct，TCubeTiling 仅消费）；平台参数（核数/系统工作空间）运行期获取 |
| Precision Strategy ①②③④ | ✅ FP32 累加+输出单次舍入（容差实测 100% matched）；AP-004 不涉（高性能模式无 exp）；确定性 K 不跨核+enAtomic=0，双跑 bit 一致；容差判定 bf16 2^-6/ratio 0.99/max_abs 1.0 全部通过；U 物化中间舍入按 DESIGN §3.5 数值合规点 3 申报口径（实测在容差内）；⑤⑥（BT=0/NaN）不在本穿刺验证点范围（属主线迭代三 ST） |
| Memory Strategy ①②③④ | ✅ UB 单缓冲（in 32KB + out 16KB + uF32 32KB + aux ≈81KB ≤ 248KB）；wgrad 累加面 base 128×128×4B=64KB ≤ L0C 256KB；workspace U 全量 2·BT·V + 零填充行 + 系统工作空间动态获取；32B 对齐（cb 8 对齐，UB 起址 TPipe 保证） |

## 穿刺结构差异声明（不构成主线偏离）

- 双 kernel 同 stream 顺序发射（vs 主线单 kernel MIX 三段编排）：段间同步（P-3）为 A1-Main 主线验证项；本穿刺聚焦 bf16 dtype 维度（Matmul 模板实例化/FP32 累加/单次舍入/转置表达），数值链与 API 面结论均可复用。
- 行向量辅助（grad/maskedTarget/targetMask）整段常驻 UB：穿刺 shape BT≤64 可行；主线大 BT 按DESIGN §3.5 分批搬入，机制差异不影响本穿刺结论。

## 失败用例

无。

## 证据

- 运行日志：`runlog_npu.log`（本目录，含全部 3 case 编译/tiling/运行/验证输出与确定性双跑 md5）
- 工程源码：本目录 `op_kernel/`、`op_host/`、`scripts/`、`CMakeLists.txt`、`run.sh`
- 远程工作目录：`/home/w30038782/probe_bf16/probe_highperf_bf16_int64/`（容器 w30038782 同路径）
