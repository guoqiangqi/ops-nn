# K3 出包后的 TP8/B8 片段测试

本脚本从用户提供的 `probe_kda_tp8_replayssm.py` 派生，测试 PR24 合入的恢复版 MC2，源码 SHA256 为 `fabeec4d9ee870c4c6d2a8b9be150356e7ce15fb16a1fd464ed9a52129063f0a`。

## 出包与安装

从包含本次 K3 group 修正的仓库执行，使用匹配的 DSL 0.8.0 与个人 CANN Toolkit：

```bash
export CANN_ENV=/home/c00947090/Ascend/ascend-toolkit/set_env.sh
export MC2_CANN_ROOT=/home/c00947090/Ascend/ascend-toolkit/latest
export CANNBOTDSL_WHEEL=/实际路径/cannbotdsl-0.8.0-匹配Python和ARM的wheel.whl
bash net/native_package/run-build.sh --group k3 --target dav-3510
# 在测试使用的 Python 环境安装刚生成的 K3 wheel：
python3 -m pip install --no-deps --force-reinstall net/native_package/output/groups/k3/wheels/*.whl
```

上述 Toolkit 与 DSL 路径必须对应实际安装位置。构建仍须使用本项目已有的 CPU 编译隔离环境；此处没有执行远端编译或改变系统组件。K3 包已选择 Commit、原版 ReplaySSM 与 MC2；构建器还会装入 `_mc2` CCU/tuner 与完整性资源。只安装旧 `tp8_mc2` 小包会缺 Commit，测试在启动前报错。不要混装两个提供 `ops` 的分发。

## 在 10239 顺序运行

只需一个 `probe_k3_tp8_mc2.py` 文件也可运行。在已安装新 K3 wheel 的 Python 环境执行：

```bash
python3 /脚本路径/probe_k3_tp8_mc2.py --launch --repo /data/c00947090/实际仓库 --mode eager
# 前一项退出后再运行图模式：
python3 /脚本路径/probe_k3_tp8_mc2.py --launch --repo /data/c00947090/实际仓库 --mode npugraph_ex
```

该 `.py` 内置环境、资源与 qrun-next 门禁，无需另带 `.sh`；`--repo` 指向实际仓库根目录，以保留它的 `install` 路径。

```bash
# 先检查安装内容；只用标准库，不导入 torch、不访问 NPU。
python3 test/mega_recurrent_kda_replayssm_mc2/probe_k3_tp8_mc2.py --check-package

# 首次先 eager，等待退出后再运行下一条。
python3 test/mega_recurrent_kda_replayssm_mc2/probe_k3_tp8_mc2.py --mode eager

# eager 通过后，验证与测量 fullgraph npugraph_ex。
python3 test/mega_recurrent_kda_replayssm_mc2/probe_k3_tp8_mc2.py --mode npugraph_ex
```

用已安装 K3 wheel 的解释器运行该文件。脚本在同一 shell 准备 Toolkit、repo/install PYTHONPATH 与 autoload=0，先检查当前可用内存/磁盘各至少 16 GiB、自己的 active jobs 为空，再以 qrun-next FIFO 前台申请八卡、300 秒。保留调度器注入的可见卡；预约内逐 rank 核对 ACL 映射、32 AIC/64 AIV 与初始化前 12 GiB 卡内空闲。不会自动重试、取消或释放预约。每次创建独立结果目录并保留 qrun.log、每 rank 结果与 Native 命中报告。

`--check-package` 不导入 Torch 或访问 NPU，输出实际 Python、`ops` 根目录和分发名称。若缺少通信清单，会给出选中的安装位置和重新编包、核对 wheel、安装的步骤，不创建替代 JSON。出包前会逐字节核对实际 wheel 中的 staging 资源；启动前还会核验 CCU 二进制及 tuner 源码、头文件和二进制哈希。

脚本要求 **AG 后总 B64，即每卡 B8**，固定 S8/N12/D128/H7168。原文件默认的总 B8（每卡 B1）不受合入版支持，传 `--batch-size 8` 会明确拒绝。`--batch-size` 仍表示 AG 后总数。

## 对片段的适配

- Commit 与 AG 保持原先事件依赖，在不同流重叠；等待 Commit 后再进入 Verify。
- AG 直接写入预分配 `[64,8,7168]`，每次传同一 hidden 存储；`dt_bias` 已是 `[12,128]`，直接复用该对象。
- MC2 保留原 21 参数，增加 `group=rs_group`。结果已完成 RS，展平为原片段的 `[64,7168]`；不再调用第二次 RS。
- 两条路径都使用 CCU-MS 的 RS group=5。参考为原版 KDA＋完整原生 CCU RS；这不是原文件 group=3 的 AIV 对照。启动 HCCL 前从已安装包的 receipt 设置并校验严格 tuner。
- 相同种子独立构造两份权重/状态。先 eager 准备 Native/CCU，再捕获图；只在计时外清零和 prime。计时期间 Commit/Conv/replay 连续演进，不插入 reset、clone 或每 call 同步。

默认检查四轮演进：原生参考输出与 Conv/replay/checkpoint 对比（rtol=.005/atol=.005）、CPU Commit 参考与 Verify 后 checkpoint（1e-6）、保留 Conv 0 行、三次输出 NaN 重放。图模式另检查一次相同演进，并拒绝计时阶段 Dynamo 新捕获和 Native 后端重新编译。计时后检查所有状态有限且输出/checkpoint 非零。

输出同时报告 native 与 mc2 的完整片段 event/wall 时间。每个样本是一段连续调用的均值，先 max-rank 再取样本中位数；包含 Commit＋AG＋KDA＋RS 及提交间隙。**不能与 265.675 μs 的 compute＋RS 硬件 Task 数据直接比较。** 这里没有独立 KDA CPU golden、物理 NZ 读回或实际 Task/CCU 引擎日志审计，不替代完整硬件验收。

本次只做本地静态/编包选择检查；新脚本、新 K3 整包未在远端构建或上板运行。失败应保留现场并按具体错误处理，不放宽容差或自动回退。
