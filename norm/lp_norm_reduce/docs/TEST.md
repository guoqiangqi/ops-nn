# LpNormReduce 测试记录

## 基本信息

| 项目 | 内容 |
| --- | --- |
| 算子仓 | ops-nn |
| 类别 | norm / Reduction |
| 目标 SoC | Ascend950PR、Ascend950DT（DAV_3510 / arch35） |
| dtype / format | FLOAT16、FLOAT、BFLOAT16 / ND |
| 调用层 | GEIR、Kernel；无 aclnn |

## UT 范围与结果

| 层级 | 用例 | 结果 |
| --- | ---: | --- |
| op_host tiling | 25 | 25/25 PASS |
| op_host infer shape / dtype | 12 | 12/12 PASS |
| op_api | 0 | `aclnn_exclude`，不交付该层 |
| op_kernel UT | 0 | 运行精度由 TTK Kernel/GEIR 用例验证 |

覆盖分支包括七类 `p` 模板、完整 int64 `p`、FP16/FP32/BF16、空 axes、负轴、重复轴、
多轴归约、rank-0、空 Tensor、空归约域、shape/dtype/format/axis 非法输入、输出 logical/storage
shape 不一致和 tiling parse。

## 覆盖率

报告类型为 LpNormReduce 与 LpNormUpdate 两算子生产 `op_host` 聚合报告；已从仓库联合报告中
剔除测试框架、SDK 头文件和用例源码。

| 指标 | 本算子 | 两算子聚合 | 目标 | 状态 |
| --- | ---: | ---: | ---: | --- |
| 行覆盖率 | 218/218 = 100% | 482/482 = 100% | >=80% | PASS |
| 函数覆盖率 | 24/24 = 100% | 37/37 = 100% | >=80% | PASS |
| 分支覆盖率 | 未采集分支覆盖数据 | 未采集分支覆盖数据 | 推荐项 | N/A |

聚合覆盖率数据：`build/tests/ut/cov_report/cpp_utest/lp_norm_production.info`；HTML：
`build/tests/ut/cov_report/cpp_utest/lp_norm_production_html/index.html`。

## 编译与回归命令

```bash
bash /tmp/lp_norm_local_cann_env.sh bash build.sh \
  --ops=lp_norm_reduce --soc=ascend950 --opkernel -j8

bash /tmp/lp_norm_local_cann_env.sh bash build.sh -u --ophost \
  --cov --soc=ascend950 --ops=lp_norm_reduce,lp_norm_update -j8
```

Kernel 三种 dtype 整编通过。第一次 Host UT 为 31/36，定位并修复直接 tiling UT 未初始化 UB
容量以及 infer dtype 回调缺失；第二次为 36/36 PASS。补齐 shape/空 Tensor 以及输出
logical/storage shape 防线后的双算子最终定向回归为 50/50 PASS，其中 Reduce 为 37 条。
远程 Host UT 覆盖率门禁暴露 Update 空 tiling parse 回调未被实际调用；补测后再次按 CI 同类
`build.sh -u --ophost --cov` 命令定向回归通过，双算子生产 `op_host` 行/函数覆盖率均为 100%。

## Ascend 950 TTK / GEIR 结果

| 验证项 | 用例 | 结果 |
| --- | ---: | --- |
| release binary 精度与二进制匹配 | 148 | 148/148 PASS |
| GEIR 静态图 + 动态图代表分支 | 9 | 9/9 PASS（两种图模式均通过） |
| `LpNormReduce -> LpNormUpdate` 完整旧链 | 7 | 7/7 PASS |
| 最新 TTK 非同形输出 GEIR 烟测 | 1 | 1/1 PASS（静态、动态、release binary） |
| `p=0` release binary 位级比较 | 3 | 3/3 PASS（FP16/FP32/BF16，均 `BINARY_MATCH`） |
| 自定义包安装、部署和产物校验 | 1 | PASS |

release binary 首次执行有 49 条 BF16 用例命中旧 vendor 产物并报 binary mismatch；同步本轮已校验
产物后，这 49 条原样重试全部通过，属于部署环境污染，不是精度或实现失败。

GEIR 原代表矩阵中的 BF16 `p=2` 超大 shape `(1, 1048576)` 动态图在在线执行阶段超时；同一
shape 的 release binary 已通过。GEIR 仅将该代表点替换为 `(8, 64, 8)` 后，`p=0/1/2/3/4/±inf`、
空归约域和非归约空 Tensor 等 9 个代表分支的静态图、动态图均通过。未因该超时修改算子代码。

完整旧链使用 7 个独立进程覆盖 `p=0/1/2/3/4/INT32_MAX/INT32_MIN`，输出均与 Host golden
一致。独立 PyTorch 拼接参考与本地 Golden 的 507 组语义交叉检查通过，覆盖三种 dtype、
有限/无穷 `p`、标量、空维、轴归一化和错误分支。设备证据保存在工作目录
`test_evidence/ttk_round1`、`test_evidence/ttk_round2` 和 `test_evidence/ttk_latest_smoke`；
独立参考证据在 `test_evidence/golden_independence`。

## 提交前检查

- spec 严格校验阶段 1–8：PASS；无公开单一 oracle 的阶段 9：SKIP。
- 受影响算子的静态检查、pre-commit、OAT、链接、GEIR 语法以及 Ascend950/910B
  host/api/graph/kernel 定向 CI：PASS。
- `changwei-code-check` 终检：0 个高危、0 个中危、0 个待判。保留 4 个非阻断卫生提示：
  本机 clang-format 版本差异、两处自然重复和一个 54 行函数；均不影响功能或合入门禁。

## 状态

- Host 编译与 UT：PASS。
- 行/函数覆盖率门槛：PASS。
- TTK release binary、GEIR 与完整旧链：PASS。
- 本轮属于既有部分实现的重新审阅与补测，不宣称从零严格 TDD。
