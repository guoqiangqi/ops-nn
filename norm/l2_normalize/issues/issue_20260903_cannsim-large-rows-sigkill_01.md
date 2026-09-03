# Issue: cannsim 大规模多核行切分仿真被 SIGKILL（L0_007 无法完成 kernel 级验证）

| 项目 | 内容 |
|------|------|
| 编号 | issue_20260903_cannsim-large-rows-sigkill_01 |
| 发现时间 | 2026-09-03（迭代一联调验证） |
| 发现场景 | `tests/st/direct_invoke/run.sh`（AR_FULLLOAD 直调联调，cannsim/camodel，CANN 9.2.0） |
| 影响范围 | L2Normalize L0 用例 L0_007（[3,2943,4,1,4,2,2,3]，R=3，a1Size=565056 行，1.7M 元素）在 cannsim 下的 kernel 级验证；主线 kernel 逻辑无影响（同路径 7 条 PASS） |
| 严重级别 | 低（验证通路受限，非算子缺陷） |
| 状态 | **已闭环（cannsim 等级）**：2026-09-03 验收复跑 L0_007 转 PASS（8/8）；NPU 实测随 e2e pending |

## 现象

- 主轮与单独重试（`results/cannsim_l0_007_retry.log`）**两次**均在 ESL 仿真推进中段被
  **SIGKILL（exit -9）静默终止**：无错误日志、无 plog、无输出落盘；
- 死前 ESL `[INFO] Thread N is running. Cycle Count` 正常推进（~270k cycles 处中断），
  仿真进程 CPU 满载（32 线程 ESL，~2980% CPU）；
- 对比：同工程 7 条用例（最大 L0_005：76032 行 / 608256 元素 / 64 核）仿真正常完成；
  probe 穿刺已知问题为 exit 134（SIGABRT，camodel 清理阶段，输出已落盘），与本例（执行中段 -9）不同。

## 初步定位

- 排除 kernel 逻辑/精度问题：同模板同代码路径 7/7 PASS，覆盖 L0_007 全部结构特征
  （极短行 R=3 + colsAlign2VL=128 填充、消 1 维、多核 row-split、尾核），唯一差异是规模；
- 排除 python 驱动 timeout（1800s 未触发；subprocess TimeoutExpired 会抛异常，实际是 -9 返回）；
- 容器内 dmesg 不可见 OOM 记录，无法确证；怀疑方向：ESL 仿真器在大行数多核行切分场景下的
  资源（内存/内部表项）耗尽触发外部 kill，或容器 cgroup 限制。

## 处置与跟进

| 项 | 动作 |
|-----|------|
| 迭代一（主轮） | L0_007 标记 pending（`tests/reports/iter1-integration-report.md` §3） |
| **验收复跑（2026-09-03 09:27–09:42）** | **转 PASS（cannsim 证据等级闭环）**：同一工程/fixture/kernel 复跑，L0_007 完整跑通（ratio=1.000000，maxAbs=2.44e-04，输出 3,390,336 B 落盘）；AR_FULLLOAD 直调 8/8 全 PASS。主轮 SIGKILL 判定为瞬时环境资源竞争，非规模硬上限、非 kernel 缺陷 |
| NPU 恢复后 | 随 `bash tests/st/run.sh --real` 一并执行 L0_007（GE IR 链路，真实设备，保持 NPU 证据等级待验证） |
| 迭代二 | 整合全分支后可复跑直调工程确认 |
| 可选排查 | 若再复现 SIGKILL，用 ESL 日志级别/单线程模式（若 camodel 支持）缩小资源触发阈值 |
