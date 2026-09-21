# CV 派发探针交接文档

## 一、要解决的问题（背景）

主分支 tiling 中写死了核数上限，**必须移除，不允许强设 blockDim**：

```cpp
// matmul/fused_linear_cross_entropy_loss_grad/op_host/..._tiling.cpp:30
constexpr uint32_t MAX_AIC_NUM_950PR_WORKAROUND = 27U;   // ← 写死，待移除
```

候选正确解（待本探针验证）：

```cpp
aicNum = std::min(ascendcPlatform.GetCoreNumAic(), ascendcPlatform.GetCoreNumAiv() / 2);
```

## 二、已确认的事实链（不要重复验证）

1. **硬件健康**：Blaze mxfp8 matmul 直调探针，四卡（dev1/5/6/7）核数 1~28 全档
   PASS，28/28 AIC 块派发，多轮复跑稳定。**坏核不存在**。
2. **AIV 派发上限 54**（见 `/data1/m00813309/gitcode/ENV_ISSUES_950PR.md` §6.3）：
   - 950PR：AIC 28 个（全可用），AIV 56 个物理、**只有 54 个可派发（2 个系统保留）**
   - `blockDim=28`：MIX_AIC_1_2 kernel 仅派发 54/56 AIV（block27 的 AIV idx=54/55 缺席）
   - `blockDim=56`：仍只派发 54 AIV → **AIV 上限与 blockDim 无关，是平台硬行为**
   - 后果：全核计数屏障（flag 计数）等不到 block27 → 挂死（历史"28 核吞块/坏核"误判的真相）
3. **cap27 的本质** = `54 ÷ 2`（可用 AIV / 每块 2 个 AIV），是实测倒推值，非查询。
4. **matmul 为什么不受影响**：纯 cube 不占 AIV；本算子是 MIX（1 AIC + 2 AIV/块）。
5. 同步方案已定稿（主分支 `f2645655f`）：全平台统一 flag 计数屏障
   （`PipeBarrier<pipe>` + `CrossCoreSetFlag<0>` + `WaitFlag`），零 SyncAll、
   零平台分支；配套 `SetScheduleMode(1)`（仅 950）。200+100+100 条三方验证通过。

## 三、本探针要验证的猜想

| # | 猜想 | 验证方法 |
|---|---|---|
| 1 | `GetCoreNumAiv()` 在 950PR 返回 **54（可用数）** 而非 56（物理数） | 跑探针，看 tiling 的 stdout 打印 |
| 2 | `blockDim=28`（去 cap）时 MIX kernel 仅 54 AIV 派发（复现 §6.3） | 数 kernel printf 的 VEC 行数与编号 |
| 3 | `blockDim = min(AIC, AIV/2)` 时全派发、算子正常完成 | 改 tiling 后重跑对比 |

若猜想 1 成立 → 直接把 cap27 替换为 min 公式（PR 已备好改法），PR/DT 自动正确。
若返回 56 → 需向 CANN/driver 侧要"可用核数"查询接口（driver 问题单已有：
见 ENV_ISSUES §7，"空闲设备 28 核为何无法同时驻留、保留核可否查询"）。

## 四、探针代码说明（本分支）

基于主分支 `f2645655f`，改动两处（见 commit diff）：

1. **tiling.cpp（HighPerfTilingFunc）**：去掉 cap；`aivNum` 改用
   `GetCoreNumAiv()` 实查；printf 打印 `[cvprobe] GetCoreNumAic=.. GetCoreNumAiv=..`
2. **kernel high_perf.h（Process）**：替换为探针体——无屏障、无计算，
   每核 printf 自己的类型与编号（`[cvprobe] VEC <idx>` / `CUBE <idx>`）。
   注意：cube 侧 printf 历史上无输出（已知限制），核心数据是 VEC 行。

## 五、操作步骤（接手人照做）

### 环境

- NPU 机：`sshpass -p 'Turing2012#' ssh -p 10120 root@123.60.114.238`
- CANN：`/data1/m00813309/cann_20260916/cann-9.3.0`（source set_env.sh）
- worktree：`/data1/m00813309/gitcode/ops-nn-cvprobe`（分支 `cvprobe`）
- 设备：dev1/dev6/dev7 健康（dev5 Alarm、dev0/2 Alarm、dev3 PCI 掉线）

### 构建 + 装包

```bash
cd /data1/m00813309/gitcode/ops-nn-cvprobe
rm -rf build build_out kernel_meta
source /data1/m00813309/cann_20260916/cann-9.3.0/set_env.sh
export ASCEND_OPP_PATH=$ASCEND_HOME_PATH/opp
bash build.sh --pkg --vendor_name=customize_cvprobe --soc=ascend950 \
  --ops=fused_linear_cross_entropy_loss_grad -j 8
# 装到独立 vendor（不动正式包 customize_nn）
rm -rf $ASCEND_HOME_PATH/vendors/customize_cvprobe_nn
export TMPDIR=/data1/tmp_extract
cd build_out && ./cann-ops-nn-customize_cvprobe_linux-x86_64.run \
  --install-path=$ASCEND_HOME_PATH --force
```

### 跑探针（1 条小 case 即可）

```bash
source /data1/jp/ops-test-kit/.venv/bin/activate
cd /data1/m00813309/gitcode/ops-test-kit
ASCEND_OPP_PATH=... ASCEND_CUSTOM_OPP_PATH=<CANN>/vendors/customize_cvprobe_nn \
ASCEND_DEVICE_ID=1 LD_LIBRARY_PATH=<vendor>/op_api/lib:... \
python3 -u -m ttk aclnn -i /data1/flceg_test/probe1.csv \
  --plugin /data1/m00813309/gitcode/ops-nn/matmul/fused_linear_cross_entropy_loss_grad/tests/assets \
  --warmup false --task-prof false --dev 2 --device-whitelist 1 --pc 1 \
  --compare close --npu-timeout 200000 -o /tmp/cvp_out.csv
```

- probe1.csv = `head -2 /data1/flceg_test/xpu_200.csv`（bt10240 bflo，带 softmax → 走 HighPerf 分支）
- **tiling 的 `[cvprobe]` 打印在 ttk 日志 stdout**（host printf）
- **kernel 的 VEC/CUBE printf 在 plog**：跑完后查
  `/root/ascendlog/plog/plog-*.log`（或按时间找最新），`grep cvprobe`

### 判定

1. `[cvprobe] GetCoreNumAic=?  GetCoreNumAiv=?` → 直接回答猜想 1
2. VEC 行去重计数：54 条（idx 0..53）→ 猜想 2 成立；
   56 条 → 与 §6.3 矛盾（需复核）
3. 轮 2：把 tiling 的 blockDim 换成 min 公式（保留 printf），重建重跑，
   期望 54/54 全派发且无缺失 → 猜想 3 成立 → 直接提 min 公式替换 cap27 的 PR

## 六、验证资产清单（/data1/flceg_test/）

| 资产 | 用途 |
|---|---|
| `xpu_200.csv` | hp 模板三方 200 条（已过 100，BT 8192~11264） |
| `xpu200_mem100.csv` | mem 模板 100 条（三方已全过） |
| `xpu200_largeBT.csv` | 大 BT 80 条（hp，跑到 4/80 被暂停，可续） |
| `gen_hp20.csv` / `gen_mem20.csv` | 泛化抽样各 20 条（已过） |
| `hp_regress20.csv` | hp 回归子集 20 条（已过） |
| `xpu200_runner.py` 系列 | 断点跑批器（改 CSV/STATE/DEVICE_POOL 即复用） |
| `ENV_ISSUES_950PR.md`（/data1/m00813309/gitcode/） | 环境问题完整档案（§6/§7 必读） |

GPU 三方隧道：`127.0.0.1:19095 → 176.176.0.132:9190`（torch，A100-40G），
保活脚本 `t19095_watchdog.sh`；ttk 配置 `ops-test-kit/ttk.conf.yaml` 已指向 19095。
注意 19097 端口被 benchsite 平台占用（tf），勿用。

## 七、其他遗留问题（按优先级）

1. **cap27 移除**（本探针验证后落地）
2. **910B 回归**：统一同步代码（PipeBarrier/mode0/配平）在 910B 零实测，
   历史验证基于旧形态——需 CI 或设备回归
3. DT 满核抽查：本机 `ops-nn-dtfix/build_out/cann-ops-nn-customize_dt_linux-x86_64.run`
   （9.2.0 构建）已就绪未跑；DT=32 AIC，验证 min 公式在 DT 的取值
4. labelSmoothing≠0 用例：所有用例均为 0，平滑分支零覆盖
5. 大 BT 80 条三方：续跑（约 20 小时）
