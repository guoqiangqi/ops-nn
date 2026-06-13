# TTK 950 验证报告 - threshold_grad_v2_d

## 状态: ✅ 通过（功能 129/129 100% 双千双万，72 thr≠0 + 57 thr=0 全过）

## 验证摘要
| 验证项 | 结果 | 详情 |
|-------|------|------|
| 环境 | ✅ | Ascend950PR_9579，CANN 9.1.0（/workspace/Ascend0606/cann-9.1.0），非OOM |
| CSV | ✅ | VALIDATE OK，129 功能 + 8 异常，双千双万容差锁定不变 |
| 安装 | ✅ | 基础 config threshold_grad_v2_d.json 存在，config命名SEGV消失 |
| libopapi 链接 | ✅ | patchelf --add-needed libopapi.so 补 l0op::ReluGrad/Contiguous/ViewCopy |
| 执行 | ✅ | 129/129 完成（覆盖率 100%），单例冒烟 L0_001 PASS 先行 |
| 精度 | ✅ | 通过率 100%，容差 0.001 双千 + 整型 0 严比，不降标 |

## 关键指标
- 总功能用例: 129（72 thr≠0 + 57 thr=0）
- 已执行: 129（100%）/ 通过: 129 / 失败: 0
- thr≠0: 72/72 PASS；thr=0: 57/57 PASS
- 容差: ((0.001,0.001)) fp16/bf16 双千；整型 ((0,0)) 严比；不降标
- 异常用例: 8（L2-001..009 expect=exception，参数校验负向）

## 根因复盘（本轮 SEGV）
TTK aclnn 引擎 ctypes.CDLL(RTLD_LOCAL) 加载 vendor libcust_opapi.so，
其 NEEDED 缺 libopapi.so → l0op::ReluGrad/Contiguous/ViewCopy 未定义符号 →
acl_get_workspace dlopen 段错误(rc=139)。基础符号本在 cann-9.1.0 libopapi.so(T)，
仅打包未声明依赖。patchelf --add-needed libopapi.so + RUNPATH lib64 修复，
单例冒烟即 PASS，全量 129 零回归。

## 路径
- CSV: tests/st/aclnnThresholdBackward/aclnnThresholdBackward_ttk.csv
- 结果: tests/reports/ttk-output-final.csv
- 本报告: tests/reports/ttk-950-report.md
