# NLLLoss (ascend910b) 开发日志

## 需求来源
- 任务：SoC 扩展 —— 为已提升算子 `loss/nll_loss`（当前仅 ascend950/arch35）补 **ascend910b 原生 AscendC(MemBase, DAV_2201)** 实现。
- 新算子落地：`experimental/loss/nll_loss/`（隔离于已提升算子，语义/接口对标已提升 ascend950 版，数值对标 `torch.nn.functional.nll_loss`）。
- OpType：首选 `NLLLoss`（与已提升算子隔离共存，参照 smooth_l1_loss_v2 先例）；若构建期注册冲突则切 `NLLLossV2` 并同步 `aclnnNLLLossV2`。
- 完整需求见 kickstart（`ops-registry-invoke-workflow` 方式，自带 Kernel/Tiling + aclnn 接口层）。

## 环境
- CANN 9.0.0（`/usr/local/Ascend/cann-9.0.0`），Ascend env 全子 shell 继承。
- NPU：8× Ascend 910B3（ascend910b，arch 2201，DAV_2201，Ascend C MemBase 编程模型）。
- torch 2.9.0+cpu / torch_npu 2.9.0.post2，`torch.npu.is_available()=True` —— NPU 张量可用，**PyTorch 精度验收可在 NPU 上跑**。
- 构建：仓库根 `build.sh --ops=... --soc=ascend910b --experimental`。

## 流程说明（务实裁剪）
- 采用 `ops-registry-invoke-workflow` 的阶段结构（需求/设计 → 开发 → 精度验收 → 文档），
  但本仓**未部署** workflow 的 CP2/CP3 全量机器证据校验基座（`ops/ascendc-st-design`、`ops/ascendc-whitebox-design`
  生成器不存在），故白盒 provenance/pytest-collect/黑盒因子 CSV 那套机器门禁在本环境不适用；
  以「真实 NPU 精度验证 + GT2 aclnn 可解析符号 + GT6 无抑制注释」为务实验收基线，逐阶段本地提交。
- 分支：直接在 `worktree-nll-loss-ascend910b` 提交；不另开分支、不打 tag、不 merge master、不 push。

## 硬门禁
- GT2：`op_api/aclnn_nll_loss.{cpp,h}` + L0 `op_api/nll_loss.{cpp,h}` + `tests/ut/op_api/test_aclnn_nll_loss.cpp`；
  部署后 `nm -D $ASCEND_CUSTOM_OPP_PATH/op_api/lib/libcust_opapi.so | grep aclnnNLLLoss*GetWorkspaceSize` 非空。
- GT6：`check_no_suppressions.py experimental/loss/nll_loss` 退出 0（禁止 // NOLINT / cppcheck-suppress / #pragma diagnostic ignored / clang-format off 等抑制注释）。

## 开发状态
| 阶段 | 任务 | 状态 | 时间 |
|------|------|------|------|
| 1.1 | 开发准备（LOG/issues/目录） | ✅ | 2026-07-10 |
| 1.2/1.3 | 需求分析 + 方案设计（REQUIREMENTS/DESIGN/PLAN） | ✅ | 2026-07-10 |
| 1.4 | 测试设计 | ✅(务实：op_api UT 矩阵 + probe NPU 精度谐架代替全量 TEST.md/黑盒因子) | 2026-07-10 |
| 2 | 开发（op_host/op_kernel/op_api）+ 构建 + 部署 + NPU 精度 | ✅ | 2026-07-10 |
| GT2 | aclnn 符号可解析（部署 .so 实测） | ✅ | 2026-07-10 |
| GT6 | 无抑制注释（check_no_suppressions 退出0） | ✅ | 2026-07-10 |
| 3.1 | 精度自测（NPU aclnn 直调 vs torch golden，20/20 过） | ✅ | 2026-07-10 |
| GT3 | ATK 正确性测试（pyaclnn vs cpu golden，真实 NPU，32/32 过） | ✅ | 2026-07-10 |
| 4 | 对比测试（vs 内置 aclnnNLLLoss 组合基线，真机 host wall-clock） | ✅ | 2026-07-10 |
| 4.5 | 性能调优 bounded loop（2 迭代，geomean 1.37→0.519 ≤0.60 达成，精度全程 32/32） | ✅ | 2026-07-11 |

## 交付物清单
- docs/LOG.md, docs/REQUIREMENTS.md, docs/DESIGN.md, docs/PLAN.md, docs/TEST.md
- op_host/, op_kernel/, op_api/, op_graph/, tests/, examples/, README.md, CMakeLists.txt

## 开发记录
- 2026-07-10 1.1 开发准备完成：创建算子目录、LOG、issues/、probe/。已通读已提升 ascend950 版
  op_host/op_api/op_kernel（接口真值源），确认 aclnn L2/L0 层已 arch-aware（DAV_2201 分支齐全），
  且对 910b 会把输入归一化为 2D [N,C] fp32/bf16 + target int32/int64 后再入 kernel。
- 2026-07-10 阶段2 开发完成（ascendc-ops-developer 子任务）：OpType=NLLLoss（无注册冲突，experimental 独立扫描）。
  op_host def 仅 AddConfig("ascend910b")；op_kernel 按 N 维切分 + 逐样本 gather(xGm.GetValue) + float 累加 +
  跨核 atomic-add（对标 l2_loss）；op_api 移植已提升实现（真实 ADD_TO_LAUNCHER_LIST_AICORE(NLLLoss) 调用路径）。
  `build.sh --ops=nll_loss --soc=ascend910b --experimental --pkg` 成功，4 个 kernel 二进制（FLOAT/BF16×INT32/INT64）；
  部署至 opp_deploy/vendors/custom_nn。
- 2026-07-10 踩坑：BF16 kernel 编 `not support bf16 type cast`（DAV_2201 标量 bf16→float 不支持）→
  改为读 uint16 位 `<<16` 精确 widening 到 float（Bf16BitsToFloat），保留 FLOAT 直读路径；根因修复，未用任何抑制注释（GT6）。
- 2026-07-10 门禁与精度（主 Agent 独立复核）：
  - GT2 ✅：`nm -D opp_deploy/.../op_api/lib/libcust_opapi.so | grep aclnnNLLLoss` → `T aclnnNLLLoss` + `T aclnnNLLLossGetWorkspaceSize`。
  - GT6 ✅：check_no_suppressions.py 退出 0。
  - 精度 ✅：C++ aclnn 直调部署 .so on NPU vs torch nll_loss_forward，20/20 通过
    （FLOAT/FP16/BF16 × INT64/INT32/UINT8 × none/sum/mean，单/多核，ignore_index，边界 N=251/大 N=20000，ignore-all mean→0）。
  - 遗留：op_api UT 已交付未单独编跑（GT2 以符号解析为准）；性能软目标未测；x=[C]/4D 未经 kernel 走通（1D 上游 unsqueeze，4D 属另一算子）。
- 2026-07-10 阶段3 GT3 ATK 正确性测试（ascendc-ops-tester 子任务 + 主 Agent 独立复跑）：
  新作 ATK aclnn 用例集 `tests/st/aclnnNLLLoss/{atk_aclnnNLLLoss.json(32 例), executor_aclnnNLLLoss.py}`。
  golden=`aten.nll_loss_forward`(fp32)，standard=`double_benchmark`（浮点社区标准）。覆盖 dtype{fp32/fp16/bf16}×
  target{int32/int64/uint8}×reduction{none/sum/mean} + weight 有/无(全1) + ignore 命中 + ignore-all→0 + 单核(N=251)/多核(N=20000)。
  `atk node --backend pyaclnn --devices 0 node --backend cpu task -c ... -p ... --task accuracy -cp` 真实 NPU 跑 **32/32 通过**（主 Agent 独立复跑复核一致）。
  判据落盘 `tests/reports/atk_result.json`（verdict=PASS）。
  环境踩坑：ATK 可选 TF 后端在 torch 已加载后 import tensorflow 触发原生符号冲突段错误（非算子/用例缺陷）→ 用 PYTHONPATH 屏蔽 tensorflow（stub 抛 ImportError），executor 保持干净无抑制注释。
- 2026-07-10 阶段4 对比测试（ascendc-ops-developer 子任务 + 主 Agent 汇编报告 + 独立复核基线检测）：
  基线检测 A(命中 libopapi.so aclnnNLLLoss)/B(命中 aclnn_nll_loss.h)/C(未命中 ascend910b AICore kernel) → 默认基线=内置 aclnnNLLLoss 组合实现（可运行）。
  ATK 两节点 pyaclnn-vs-npu 的 npu 基线侧 profiler 采不到（op_summary null，device_perf=0）→ 改用 env-switch host wall-clock 统一口径。
  真机 device0 测 9 例：custom vs 内置基线，geomean 加速比 0.73（小 N 领先 1.36–1.73×，大 N 落后 1.8–3×）。软性能目标(≥1.67×)未达，非阻塞；perf-tune(step 4.5) 未开启。
  绑定证据三重（ldd + workspace 指纹 33MB vs ~0 + 去 OPP 对照塌缩）。报告 docs/comparative-report.md，判据 tests/reports/perf/perf_results.json。
- 2026-07-10 阶段5 收尾：新增 KEEP 文档 README.md + docs/aclnnNLLLoss.md（按实验 ascend910b op 实况写，dtype/SoC/公式/错误码准确）。
  CMakeLists 已是 experimental op_api 约定形式 add_modules_sources(DIR ... aclnn_exclude)（49 个同类 op 一致，build 已验证），无需改。
  下一步 cleanup：删开发脚手架（docs 的 LOG/DESIGN/PLAN/REQUIREMENTS/comparative-report、issues/、probe/、tests/reports/），
  只保留 GT4 KEEP 集（audit_op_tree.py KEEP=23）。本 LOG 亦属脚手架，随 cleanup 移除（历史可追溯）。
- 2026-07-11 阶段4.5 性能调优（用户 opt-in，cleanup 已 revert，HEAD 恢复脚手架）——bounded loop：
  - **迭代1（保留）**：profile（msprof op 真机）定位 scalar-latency-bound（大 N scalar_ratio 0.92–0.95，逐样本 GetValue gather 3 次 GM 标量读/样本占满 scalar pipe，MTE2/vector 闲置）。
    优化=**向量化批量 gather**（批量 DataCopyPad target/x 行入 UB + Gather intrinsic 取 x[i,t]/weight[t] + ReduceSum；大 C 保留 scalar fallback，tiling 加 useVectorPath）；忽略掩码改算术 keep=min(|target−ignore|,1)（先用 CompareScalar/Select 位掩码不可靠→改）。
    精度不变量：ATK ST 32/32 PASS（double_benchmark，主 Agent 独立复跑复核）+ probe 20/20。
    性能：device kernel time 降 6–14×（fp32/mean 261.6→19.3us）；host wall-clock custom/baseline geomean 1.37→**0.613**，大 N 6 例全改善、4 例 ≤0.60（fp32/mean 0.344、bf16/none 0.433、bf16/sum 0.433、fp16/mean 0.482），无回归。现为 MTE2-bound。
    踩坑：cast float/unsigned 编译错→经有符号整型路由；首版忽略样本未清零精度 2/32→改算术 keep 乘子修复。GT6 退出0。
    下一杠杆：right-size workspace（当前固定 ~33MB，向量化后仅需 16 floats）。
  - **迭代2（保留）**：优化=**right-size workspace**——`op_host/nll_loss_tiling.cpp` 去掉模板固定 16MB `WS_SYS_SIZE`，usrSize 改为按需（多核 512B reduce slot，单核 0）+ 系统 GetLibApiWorkSpaceSize；
    `op_kernel/nll_loss.h` 的 reduce slot 改经 `AscendC::GetUserWorkspace(workspace)`（顺带修复迭代1 把 slot 写在 raw workspace 偏移 0、落在 SyncAll 系统区的隐患）。
    workspace 33.55MB→16.78MB（−50%）。精度不变量：ATK ST 32/32 PASS（主 Agent 独立复跑）。
    性能：custom host wall-clock 全 9 例 −14.5%（baseline 持平，隔离出归因），custom/baseline geomean 0.613→**0.519**，7/9 例 ≤0.60（大 N 全部 0.32–0.575），仅两小 N(N=256) 因 aclnn launch floor 主导仍 >0.60。基准有噪（±0.04），已多 run + baseline 对照隔离。GT6 退出0。
  - **停止（迭代2 后）**：软目标 geomean ≤0.60 已达（0.519）；收益递减（1.37→0.613→0.519）；剩余 >0.60 仅小 N，受 aclnn 两段式 launch/GetWorkspaceSize/sync 地板主导（非 kernel、非本次大 N 目标），继续收益边际。用 2/3 迭代预算收敛。
  - 文档更新：新增 docs/performance-report.md（基线+逐迭代+最终判定）；更新 docs/comparative-report.md（调优后比值）、docs/REQUIREMENTS.md §7（实测达成）、README.md（性能小节，KEEP 文件、自包含无脚手架链接）。atk_result.json 保持 32/32 PASS（最终 kernel 复跑一致，未再生）。
