# ND Mix 设备验证记录（2026-09-09）

## 版本与环境

在用户指定的 114 服务器、guiruoyu2 容器内执行，独立目录为 `/home/guiruoyu/codex_runs/qbmm_mix_nd_20260909`（下文记为 V）。

| 项目 | 实际版本 |
| --- | --- |
| ops-nn | 82b01f645c9b7b06c66c2bbd8333fb5b72a91461；叠加本次 TTK 兼容修复 |
| ops-tensor | 448743a2081aea06f73312627fdadac08568b3e8 |
| tensor_api 子模块 | 0b8986f7f85bc443113f26ad2377a7a513c83736 |
| ops-test-kit | 3.0.0，3f45b3f724ab9a3db66b7c8097fda5437ba8fef3 |
| CANN | /usr/local/Ascend/20260902/cann-9.2.0 |
| Python | 3.12.9 |
| 实测 NPU | Ascend950PR_9589，device 0 |

使用两仓 PR 对应源码联编，自定义包安装在 V/custom_opp；没有用预装旧算子代替迁移代码。`logs/build_env.txt`、`logs/installed_source_hashes.txt` 保存版本及安装后源文件校验信息。验证后两处 C++ 修改仅为 clang-format 排版。

## Kernel 结果

| 批次 | 随机种子/来源 | 不同用例数 | 精度 | 越界 |
| --- | --- | --- | --- | --- |
| 主矩阵 | 20260909，cases/manifest.json | 904 | 904 PASS | 904 PASS |
| AL1 补采 | 20260910，cases/al1/manifest.json | 60 | 60 PASS | 60 PASS |
| 实际 tile 边界泛化 | 20260911，cases/feedback/manifest.json | 45 | 45 PASS | 45 PASS |
| 合计 | 按 case_id 去重；不重复计入冒烟 | 1009 | 1009 PASS | 1009 PASS |

以上为本次范围内普通 ND Mix：INT8、FP8 四种配对、HIF8；合法 scale/bias/output dtype；NN/NT/TN/TT；token/channel/scalar 量化；Batch 广播、共享与分 Batch bias；INT32 bias 消减回归。完整签名和实际 Shape 以逐例 manifest 为准，不表示对任意 Shape 的穷举证明。NZ 已支持且本需求不涉及。

| 实际路径 | API level / kernel type / batch mode | 用例数 | 场景覆盖 |
| --- | --- | --- | --- |
| N0 | 2 / 2 / 1 | 786 | S01～S07、S12～S19，15/15 |
| N1 | 2 / 3 / 1 | 60 | S01～S07、S12～S19，15/15 |
| N2 | 2 / 2 / 0 | 163 | S01～S07、S12～S19，15/15 |

路径从 TTK JIT 编译命令的实际 tiling key 及同次 kernel.cpp 模板参数提取；没有依据用例名猜测路径。`results/combined_evidence.json` 与 `results/combined_manifest.json` 关联 1009 条记录；`results/coverage.json` 为 `functional_routes_passed=true`，失败记录与路径缺口均为空。原始编译记录保存在 V/ops-test-kit/kernel_meta。

可复查证据包为 V/kernel_evidence_20260909.tgz，包含 2115 个文件及逐文件 SHA256 清单；包 SHA256 为 `ab01b32e852cbd31708f5619c6ab7b2f7fc40ba16b7377e8eac3ced286389501`。已下载到本地并核对一致。包保存 Kernel 本轮完成时的结果，后续 ACLNN 结果单独归档。

首轮 RG05 候选没有命中 AL1；根据实际 tiling 反馈，将随机范围改为 M=32×[2,8]、N=32×[384,512]、K=32×[1,4] 后补采。60 条覆盖 15 场景×4 转置，全部实际命中 N1。RG07 从真实 baseM/baseN/baseK 生成 45 条边界随机样本，父用例来源见 `cases/feedback/parents.json`。本轮 manifest 保留生成时参数；新版生成器 VERSION=2，不能用新版重新生成的 Shape 冒充本轮原始输入。

## 相邻路径、负向与测试框架

另行补测两条当前仓 `tests/ut/op_host/test_quant_batch_matmul_v3.csv` 中标记为 `Key-llama2-case29`、`Key-llama2-case35` 的原始签名：M/N/K 分别为 256/4992/6656、192/4480/6656，INT8 K-C、F32 scale、F16 输出、无 bias、NT、前导 Batch=1。使用 seed=20260912 的可回放输入，两条均通过精度及越界检查，实际均命中 N0。结果为 `results/repo_network.csv`，来源哈希和原 case 名记录在 `cases/repo_network/manifest.json`。这两条不计入上表 1009 条；源 CSV 没有模型版本/层信息，因此只认定为仓内网络标签回归，不冒充完整模型证据。

- 16 条相邻 Cube 用例全部通过精度和越界检查，结果为 `results/adjacent_v2.csv`。采用当前仓 Cube golden，包含双 scalar 合并 scale 的 19-bit 截断；旧拷贝 golden 导致的一条差异已定位并修复测试适配。
- 9 条负向用例分别检查 K 不匹配、channel 长度、token scalar、bias N、bias 中间维、bias Batch、offset、HIF8/FP8 混用、低浮点配 INT32 bias。逐例确认 host checker 拒绝原因；TTK 中记录为失败符合此批预期，不纳入正向通过数。结果为 `results/negative_v2.csv`，原始原因见 `logs/ttk_negative_v2.log`。
- Python 9 项自测在容器内全部通过，包含 Torch BF16/FP8 输入回写与 INT32 bias 精确保存。本地无 Torch 时该项明确 skip。
- 为 TTK 3.0.0 增加旧式函数注册；Mix 和 Cube 分别加载指定 plugin 文件，避免目录扫描覆盖 reference；ACLNN 容差展开到 7 个 tensor 槽位。ACLNN golden 返回与输出一致的 Torch 类型，解决 TTK 混合 Torch BF16/NumPy 比较异常，未修改数值参考或放宽容差。

## 验收边界

Kernel 数值、越界与实际路径检查已完成。ACLNN 新离线包已构建并安装，17 条冒烟通过后，1011 条不同接口用例全部通过精度检查，与上述 1009 条矩阵用例及两条仓内网络标签回归逐例对应。合并结果为 `results/aclnn_combined.csv`，已校验无重复、无缺例。ACLNN 的结果不替代 Kernel 越界与路径证据。

其中 253 条开启 task profiler；为避免逐例性能采集开销，保留该批完成结果并中止余下调度，再将剩余 758 条切换为 `--task-prof=false --run=1` 纯功能验证。两批 golden、容差和默认内存检查一致，758 条全部通过且进程退出码为 0，合并流程见 `logs/aclnn_resume.json`。纯功能批使用独立工作目录，避免误读前一批性能文件；不能据此给出性能验收结论。

初次 JIT-only 包缺少离线 key、旧版比较器 BF16 异常均保留原始失败日志，不纳入通过数。迁移前 CMCT 同输入差分、真实网络签名/端到端模型与性能对照尚未完成，`full_acceptance` 保持 false。

离线验证包只编译本轮所需的 18 个 ND dtype 配置及 APILEVEL=2、KERNELTYPE=2/3，安装于 V/custom_opp_bin。筛选仅用于独立验证，原 binary.json 已逐字节恢复并通过 git diff 检查，不作为产品配置提交。

接口与网络补充证据包为 V/aclnn_network_evidence_20260909.tgz，包含 161 个文件；SHA256 为 `b443849bdfc56190eb0a93a8471647417ed5c21bcaef231ebfadba1908539d48`，已下载并核对一致。`results/final_acceptance.json` 汇总本轮实际完成项与剩余缺口。

NN PR 的首轮 pre-commit 两处格式问题已修复；编译阶段因官方 ops-tensor 初始克隆无法检出尚未合入的依赖提交而失败。应先合入 Tensor PR，再确认最终提交并更新 NN 依赖（若 squash 改变 SHA）；本轮两仓联编不能替代官方 CI。

测试修复提交为 6869f7ad1c；随后 ec0eae3e8b 合入当时最新 NN master，解决的唯一冲突是 Tensor 依赖 SHA，保留本轮配套版本。两处 C++ 变动经去除排版空白比较，内容与设备测试版本一致。Tensor PR 最新一轮 CI 17 项任务通过。
