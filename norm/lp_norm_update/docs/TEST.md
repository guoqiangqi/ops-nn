# LpNormUpdate 测试记录

## 基本信息

| 项目 | 内容 |
| --- | --- |
| 算子仓 | ops-nn |
| 类别 | norm / Elementwise |
| 目标 SoC | Ascend950PR、Ascend950DT（DAV_3510 / arch35） |
| dtype / format | FLOAT16、FLOAT、BFLOAT16 / ND |
| 调用层 | GEIR、Kernel；无 aclnn |

## UT 范围与结果

| 层级 | 用例 | 结果 |
| --- | ---: | --- |
| op_host tiling | 10 | 10/10 PASS |
| op_host infer shape / dtype | 3 | 3/3 PASS |
| op_api | 0 | `aclnn_exclude`，不交付该层 |
| op_kernel UT | 0 | 运行精度由 TTK Kernel/GEIR 用例验证 |

覆盖 `p=0/1/2/±inf/其他正整数`、完整 int64 `p`、三种 dtype 的 epsilon 规则、rank-0、
空 Tensor、多核/UB/Power 临时区、shape/dtype/format/属性非法输入和元素数溢出。

## 覆盖率

报告类型为 LpNormReduce 与 LpNormUpdate 两算子生产 `op_host` 聚合报告；已提取生产源码口径。

| 指标 | 本算子 | 两算子聚合 | 目标 | 状态 |
| --- | ---: | ---: | ---: | --- |
| 行覆盖率 | 264/264 = 100% | 482/482 = 100% | >=80% | PASS |
| 函数覆盖率 | 13/13 = 100% | 37/37 = 100% | >=80% | PASS |
| 分支覆盖率 | 无 BRDA 数据 | 无 BRDA 数据 | 推荐项 | N/A |

registration UT 会实际调用并校验 `TilingParseForLpNormUpdate` 回调。覆盖率数据：
`build/tests/ut/cov_report/cpp_utest/lp_norm_production.info`；HTML：
`build/tests/ut/cov_report/cpp_utest/lp_norm_production_html/index.html`。

## 编译与回归命令

```bash
bash /tmp/lp_norm_local_cann_env.sh bash build.sh \
  --ops=lp_norm_update --soc=ascend950 --opkernel -j8

bash /tmp/lp_norm_local_cann_env.sh bash build.sh -u --ophost \
  --cov --soc=ascend950 --ops=lp_norm_reduce,lp_norm_update -j8
```

Kernel 三种 dtype 整编通过。覆盖率检查发现原文件名
`test_lp_norm_update_tiling_arch35.cpp` 不匹配仓库的 `test_*_tiling.cpp` 收集规则；重命名并补齐
测试工具声明后，补齐 shape/空 Tensor 用例的定向 Host UT 为 13/13 PASS；双算子聚焦回归为
50/50 PASS。最终覆盖率通过 `build.sh --cov` 生成，提取两算子生产源码后已成功生成 HTML。
远程 Host UT 覆盖率门禁暴露空 tiling parse 回调未被实际调用；补测后再次按 CI 同类
`build.sh -u --ophost --cov` 命令定向回归通过，Update 及双算子生产 `op_host` 行/函数覆盖率
均为 100%。

## Ascend 950 TTK / GEIR 结果

| 验证项 | 用例 | 结果 |
| --- | ---: | --- |
| release binary 精度与二进制匹配 | 105 | 105/105 PASS |
| GEIR 静态图 + 动态图代表分支 | 9 | 9/9 PASS（两种图模式均通过） |
| 作为完整旧链第二段 | 7 | 7/7 PASS |
| 最新 TTK 同形输出 GEIR 烟测 | 1 | 1/1 PASS（静态、动态、release binary） |

release binary 覆盖 identity/sqrt/Power、三种 dtype、尾块、多核、rank-0/rank-8、空 Tensor、
epsilon 和负输入保护。GEIR 代表矩阵覆盖 `p=0/1/2/3/4/±inf`、rank-8 空 Tensor 和负基数，
9 条静态图与动态图均通过。完整旧链由 `LpNormReduce` 示例驱动，7 个 `p` 分支均与 Host golden
一致。证据保存在工作目录 `test_evidence/ttk_round1`、`test_evidence/ttk_round2` 和
`test_evidence/ttk_latest_smoke`。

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
