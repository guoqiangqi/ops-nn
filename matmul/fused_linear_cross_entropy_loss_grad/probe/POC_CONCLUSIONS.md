# fused_linear_cross_entropy_loss_grad — P-1/P-2/P-3 POC 结论（迭代一 A1-Main）

> 环境：容器 w30038782（cann:9.0.1-950，Ascend950PR_958b，CANN 9.0.1 x86_64）
> 代码基线：flceg-a5-redev 迭代一主线（op_kernel/arch35 + op_host/arch35 + def 950 块）
> 验证时间：2026-11-20（UTC）
> 结论状态：P-2 闭合 ✅；P-1 编译面闭合 ✅ / 运行面闭合 ✅（2026-11-21 MIX AIV 分区阻塞解除，
> 根因=vendors 陈旧 ration 1:1 产物 + V→MTE3 同步缺失 + BT=0 空短路，详见
> issues/issue_20261121_mix_aiv_partition_not_executing_1.md「根因与修复」节）；P-3 机制定稿 ✅ /
> 端到端闭合 ✅（4 用例 golden 连续 3 轮全 PASS）

---

## P-1：AscendC::Matmul KFC 用法组合与 asc_opc 编译

### 已闭合（编译面，证据：容器构建成功 + kernel 二进制）

| # | 验证项 | 结论 | 证据 |
|---|---|---|---|
| P1-1 | asc_opc 构建体系下 arch35 模板 kernel 编译 | ✅ `build.sh --pkg --soc=ascend950 --ops=fused_linear_cross_entropy_loss_grad` 全链 SUCCESS；`FusedLinearCrossEntropyLossGrad_<md5>_high_performance.o` ×8 生成（fp16/bf16 × int64/int32 × bool/uint8 全签名） | build 日志（2026-11-20 16:14/16:47/17:17 三次 SUCCESS） |
| P1-2 | DAV_3510 KFC 路由（matmul_intf.h L17-21） | ✅ 容器 CANN 9.0.1 实测同 DESIGN_PREP A-3 | 容器头文件核对 |
| P1-3 | `SetTensorA(gm, isTransposeA=true)`（wgrad U^T 直表转置）+ `SetTensorB(gm, true)`（fwd weight^T）编译面 | ✅ 转置签名重载编译通过（wgrad/forward 对象实例化） | 构建成功；先例 fused_linear_online_max_sum（910b KFC）同款用法 |
| P1-4 | **C=FP32 支持面**（fwdGemm logits 累加面） | ✅ 编译面闭合：`Matmul<inputType, fwdWeightType, logitsType(fp32), biasType>` fwdMm_ 对象在 kernel 内实例化（迭代一 highPerf 不调用、迭代二 memSave 启用） | 构建成功（mix_aic/mix_aiv 分区均含该实例化） |
| P1-5 | 多 Matmul 对象共存（fwd/dgrad/wgrad ×3 同核） | ✅ 编译通过（KFC 注册路径：REGIST_MATMUL_OBJ 注册 dgrad/wgrad 两对象 + tiling 指针对；fwd 声明共存） | 17:17 构建成功 |
| P1-6 | `matmul_tiling::MatmulApiTiling` host 侧（SetAType/SetBType/SetCType/SetBias/SetShape/GetTiling/收缩重入） | ✅ 编译+运行通过；tiny shape（M=8,N=4）实测 scM=8/scN=4（api 自适应非对齐尾块） | tiling 运行日志（plog：`flceg-arch35 highPerf mainline: ... dgradGrid=1x1(scM=8, scN=4)`） |
| P1-7 | MIX 分区编译（mix_aic_0.o / mix_aiv_0.o → fatbin） | ✅ fatbin 双分区注册成功（`FindAndProcMixKernel ... mix_aiv, mixType1=1, mixType2=2, final mixType=3, shareMemSize=8192`） | 运行时 ParseKernelMetaData 日志 |
| P1-8 | TPL 模板机制（ASCENDC_TPL_ARGS_DECL/SEL + GET_TPL_TILING_KEY host 侧编码） | ✅ TilingKey=0（highPerf×fp16×int64）运行期正确路由；声明顺序 T_IDX→T_IN→MODE 使 KEY=mode×4+inDtype×2+idxDtype 与 DESIGN §3.2 一致 | plog `Tiling Key: 0, len: 736, numBlocks: 32` |

### 运行面定稿（实测证据）

| # | 验证项 | 结论 | 证据 |
|---|---|---|---|
| P1-9 | `SIMPLIFIED_KEY None`（仓内 950 GEMM 先例选项） | ❌ **不可用**：None 使本算子被排除出 binary_info_config.json（gen_binary_info_config.py `del_null_simply_key_op` 分支），运行时 561112 "Op does not has any binary"。**定稿：取缺省 "0"**（mode-0 签名匹配；950 built-in 596 算子同模式；本算子单 kernel per 签名，无需 diy 多 kernel 键——tbmm/gemm_v3 用 None+diy 因其多 kernel 变体） | 二进制索引对比实验（14:52 前 vs 后） |
| P1-10 | `AUTO_SYNC false` + 950 MIX 组合 | ❌ **仓内无先例且不可用**：950 既有 AUTO_SYNC false 先例均为 AIC_ONLY；实测该组合输出非确定（脏内存），**定稿：950 MIX 回归缺省 --cce-auto-sync**（conv3d 系先例：无 add_kernel_sources 定制 + 显式 SyncAll/CrossCore 共存） | 15:33（auto-sync）后输出转为确定 |
| P1-11 | MIX 任务类型 | 定稿 KERNEL_TYPE_MIX_AIC_1_2（设备实测 aic=32 / aiv=64，配比 1:2；plog `aic num: 32, aiv num: 64`） | plog op_executor InitL2Phase1Context |
| P1-12 | 任务映射（tile/GEMM block → 核） | **定稿：轮转分块**（task t → 核 t % participants）。连续分块在小任务数下对"哪些 blockIdx 存在"敏感；轮转对任意核号范围安全 | 设计推演（多轮实测边界对齐） |
| P1-13 | 设备 user workspace 布局 | RESERVED_WORKSPACE(3510)=16MB（kernel_utils_constants.h 实测），GetUserWorkspace = sysPtr+16MB；host 侧 SYS_WORKSPACE_BYTES=16MB 口径正确（plog `workspaceSize_:16779776 = 16MB+U+runtime 余量`） | 头文件 + 运行日志 |
| P1-14 | **MIX AIV 分区执行** | ✅ **闭合（2026-11-21）**：根因非 custom 包路径机制限制——vendors 目录滞留旧版 ration=1:1 产物（.run 打包正确但未实际安装）致 AIV 分区派发错位；重部署后暴露并修复两处次生 bug（ProcessTile V→MTE3 同步缺失致 BT=8 row0 丢失；op_api 空输入短路致 BT=0 kernel 不发射）。修复后 4 用例连续 3 轮全 PASS（详见 issue_20261121「根因与修复」节） | 终验日志（/tmp/smoke_final_{1,2,3}.log） |

### 阻塞问题档案：MIX 单 kernel 的 AIV 分区不执行（自定义算子运行时）

**现象**：kernel 内 AIV 侧任何写入（U 物化 / BT=0 weightGradOut 清零 / 64B 心跳探针）均未落盘；AIC 侧 GEMM 正常执行（输出为真实 GEMM 结果，但消费未物化的 U）。

**定界实验矩阵**（全部在容器内完成，每轮含完整重编+官方安装器安装+smoke 复跑）：

| 实验 | 任务类型 | auto-sync | GEMM 形态 | AIV 心跳 | AIC GEMM |
|---|---|---|---|---|---|
| 1 | MIX_AIC_1_1 | off | 直连 MatmulImpl@AIC（if ASCEND_IS_AIC） | 无 | ✅ 执行 |
| 2 | MIX_AIC_1_1 | **on** | 直连 MatmulImpl@AIC | 无 | ✅ 执行 |
| 3 | MIX_AIC_1_2 | on | 直连 MatmulImpl@AIC + 轮转映射 | ❌ 未落盘 | ✅ 执行 |
| 4 | MIX_AIC_1_2 | on | **KFC 模型**（REGIST_MATMUL_OBJ + AscendC::Matmul 别名 + AIV client 驱动） | ❌ 未落盘 | ✅ 执行（服务端） |

**心跳探针设计**（kernel 内、REGIST 后、vecStage.Init 前，最小资源：64B TBuf + 4×SetValue + 64B DataCopyPad）：
`[0]=0xC0DEC0DE [1]=GetRuntimeUBSize() [2]=GetBlockIdx() [3]=GetTaskRation()` → 宿主回读全 workspace（16MB+）均为垃圾值/零，四字段无一落盘 → AIV 分区用户代码**从未开始执行**（非"早期中止于 InitBuffer"——心跳已置于最早可执行位置）。

**已排除**：
- 分区未编译/未注册（ELF `.ascend.meta.*_mix_aiv` 存在；运行时 `FindAndProcMixKernel: final mixType=3` 注册成功；`GetKernels: mix_aiv offset=19200 length=3936`）
- 二进制选择错误（`SelectBin` 日志确认命中 fp16/uint8/int64 正确 bin；tilingKey=0 匹配）
- tiling/host 链路（arch35 tiling 运行日志正常：blockDim=32，workspace=16MB+U ✓）
- op_api/安装（官方 .run 安装器 + set_env.bash 后 aclnn 全链调用成功，AIC 分区执行）
- auto_sync / 任务类型 / GEMM 形态（矩阵 4 实验均复现）

**运行时侧观测（launch 配置）**：
`StreamLaunchKernelV2: coreDim=32, taskRation=1, funcType=4, kernelVfType=2, dynamicSmSize=0`；
ELF meta：`mix_aiv: ration[0]=1, ration[1]=1, isSupportMix=1, shareMemSize=8192, dynUBufSize=0,
isSupportFuncEntry=1, functionEntryFlag=0, functionEntry=0`。
嫌疑方向（未定论，供续查）：custom 包路径下 MIX kernel 的 AIV 分区发射条件（functionEntry/VF 入口注册、
taskRation 解析（ELF ConvertTaskRation ratioValue=2 vs launch taskRation=1 不一致）、shmem/dynUBuf 配置）。

**对照参考**：built-in conv3d_v2/conv3d_transpose_v2（同 MIX 形态）可正常运行，但其由 base 包安装路径
（opp/built-in）装载；本容器内未见任何"custom 包 + 950 MIX kernel"成功运行先例（并行探针 A1-p 采用
直调两 kernel（__vector__/__cube__ 分离）形态，README 明确"单 kernel MIX 三段编排在 A1-Main 范围"）。

**建议后续路径**（迭代二优先级排序）：
1. 用最小复现工程（本算子心跳探针版即可）向 CANN 运行时侧确认 custom 包 950 MIX AIV 分区发射条件；
2. 对比 built-in conv3d_transpose_v2 与本 kernel 的 launch 日志（functionEntryFlag/VF 类型/taskRation）差分；
3. 若运行时不支持：评估(a) TPL 非模板入口 + KERNEL_TASK_TYPE 变体矩阵重试；(b) 双 kernel 编排（需 op_api
   层扩展，涉及共享层修改评审）；(c) AIC_ONLY kernel + Cube 侧执行向量化（性能受限）。

---

## P-2：def 950 块 ExtendCfgInfo 与装载链路

| # | 验证项 | 结论 | 证据 |
|---|---|---|---|
| P2-1 | `ExtendCfgInfo("opFile.value", "fused_linear_cross_entropy_loss_grad")` + `ExtendCfgInfo("softsync.flag", "true")` 组合（tbmm 先例） | ✅ 构建装载链路通过：def-config 路径生成 binary.json（8 bin）→ kernel 编译 → fatbin 装载运行（AIC 分区执行） | 全链运行日志 |
| P2-2 | dtype 声明集（D-3） | ✅ 950 块不重复声明 IO，继承全局 8 签名；binary.json 8 bin 与 A2/3 同集（fp16/bf16 × int64/int32 × bool/uint8） | gen binary.json 入库件核对 |
| P2-3 | **op_api 平台门控（重要发现）** | ⚠️ 共享 op_api `CheckPlatformSupported()` 为 910B/910_93 硬编码白名单——DESIGN"op_api 零改动自动覆盖 950"前提**对该门控不成立**。已按最小共享层修改口径追加 `SocVersion::ASCEND950`（一行，沿原 or-chain 风格；161001/161002 校验等其余逻辑零改动）。**提请 DESIGN.md §2.1/§6 评审修订** | plog 361001 复现 → 修改后消除 |
| P2-4 | 安装方式 | **必须使用官方 .run 安装器**（`--install-path=/usr/local/Ascend/ascend-toolkit/latest`，安装到 `<CANN根>/vendors/custom_nn` 并生成 `bin/set_env.bash`）。手工拷贝到 `$ASCEND_OPP_PATH/opp/vendors/` 可使 aclnn 跑通但非规范路径 | 14:57 官方安装后全链通过 |
| P2-5 | tiling 分发桩（D-1） | ✅ 运行期分发生效：`weakResolved=1, npuArch=3510`（plog）。**实现要点**：弱符号声明与 arch35 实现必须同在 `namespace optiling`（否则符号不一致 → 弱引用解析为空 → 静默回退 A2/3 路径——已踩坑并修复） | plog flceg-a5-dispatch |
| P2-6 | TCubeTiling 双侧类型 | host/kernel 共用 `"kernel_tiling/kernel_tiling.h"`（host 树符号链接 → asc/include/adv_api/kernel_tiling.h，`AscendC::tiling::TCubeTiling` 平铺结构）；host 侧 `MatmulApiTiling::GetTiling(AscendC::tiling::TCubeTiling&)` kernel-side 重载直填。CANN 9.0.1 的 `optiling::TCubeTiling`（BEGIN_TILING_DATA_DEF）为描述符类（字段私有+reserve buf），**不可**作为 plain struct 序列化载体 | 头文件实测 + 编译验证 |

## P-3：GEMM→Vector→GEMM 段间同步编排

| # | 验证项 | 结论 | 证据 |
|---|---|---|---|
| P3-1 | 段间屏障机制选型 | **定稿：KFC 模型下 AIC 分区在 REGIST 宏内进 KfcServer 服务循环后 return，不参与用户态屏障 → 段间屏障取 `SyncAll()`（默认 isAIVOnly=true，AIV 全核）**。非 KFC（直连）形态下 `SyncAll<false>`（AIC+AIV 全参与）为正确形态（fused_linear_online_max_sum 先例），两种形态的适配已在代码注释定稿 | REGIST_CUBE_OBJ 宏展开分析（kfc_register_obj.h） |
| P3-2 | AIV 自身 MTE3 排空 | tile 级 outQue `EnQue→DeQue` 排空（confusion_softmax_grad 先例形态）；屏障前各核写完即排空 | flceg_stage_vector.h |
| P3-3 | barrier 语义旁证 | `SyncAll<false>` 在 AIC 分区执行时无卡死返回（说明 AIC 到达屏障）；AIV 侧未执行（P1-14 阻塞）故 AIV-AIC 交汇完整性未验证 | 多轮运行无挂死 |
| P3-4 | flagId 保留区 | KFC 占用：`KFC_SYNC_ID=15`、`KFC_INTRA_MODE=4`（dav_c310/kfc_comm.h 实测）；自定义 CrossCore 通道规划 {8,9,10} 维持 DESIGN §3.5（本迭代未使用自定义 flag） | 容器头文件 |
| P3-5 | 端到端编排正确性 | ✅ **闭合（2026-11-21）**——4 用例（BT=8/1/13/0）golden 比对全 PASS（连续 3 轮一致）：U 物化、段间 SyncAll、KFC 双 GEMM（dgrad/wgrad）、BT=0 Fill 清零全链正确 | 终验日志（/tmp/smoke_final_{1,2,3}.log）+ issue_20261121 |

## 冒烟测试基线（供后续迭代复跑）

- 程序：`probe/test_flceg_a5_smoke.cpp`（aclnn 两段式 + CPU FP64 golden + spec fp16 容差 + U 全 workspace 位模式扫描 + AIV 心跳回读）
- 运行（容器内）：
  ```bash
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/ascend-toolkit/latest/vendors/custom_nn/bin/set_env.bash
  g++ -O2 -std=c++17 -o smoke_test probe/test_flceg_a5_smoke.cpp \
    -I$ASCEND_HOME_PATH/x86_64-linux/include -I$ASCEND_HOME_PATH/x86_64-linux/include/aclnnop \
    -I/usr/local/Ascend/ascend-toolkit/latest/vendors/custom_nn/op_api/include \
    -L$ASCEND_HOME_PATH/x86_64-linux/lib64 -lascendcl -lnnopbase \
    -L/usr/local/Ascend/ascend-toolkit/latest/vendors/custom_nn/op_api/lib -lcust_opapi
  ./smoke_test
  ```
- 诊断开关：`ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=0`（tiling/launch/ELF 元数据全量日志）
