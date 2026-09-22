# GruBlockCell 测试资产

## 目录与接线方式

| 目录 | 内容 | 如何被执行 |
|:---|:---|:---|
| `ut/op_host/arch35/` | host tiling UT（gtest，纯 host 算术、零设备依赖） | 算子 `CMakeLists.txt` 的 `add_all_modules_sources` → `cmake/func.cmake:add_all_ut_sources` **直接扫 `tests/ut/op_host`** 挂到 `nn_op_host_ut` 聚合体。构建：`bash build.sh -u --ophost --ops=gru_block_cell --soc=ascend950`（构建即运行） |
| `ttk/` | TTK 白盒用例 CSV（11 例）+ numpy fp64 golden 插件 | `cd $TTK && python3 -m ttk kernel -i <cases.csv> --plugin <golden.py>`，不经 cmake |
| `e2e_verify_grublockcell/` | GEIR 端到端通路验证工程（ascendc-op-geir-torch-verify 产物） | `cd e2e_verify_grublockcell/geir && bash run.sh`（自带独立 cmake） |

> ⚠ **本目录不放 `CMakeLists.txt`**：`cmake/func.cmake:add_op_subdirectory` 显式
> `list(REMOVE_ITEM CURRENT_DIRS tests)`，算子级 `tests/` 永不进入 cmake 子目录遍历
> （仓内 `rnn/gru_grad/tests/CMakeLists.txt` 等同为不被 include 的摆设）。UT 的
> 唯一有效接线是上表的 `add_all_ut_sources` 扫描；`tests/ut` 目录缺失时该扫描
> **静默零覆盖、构建不报错**（评审报告 D1），故新增 UT 后必须确认构建日志出现
> `[ RUN ] ...` 行。

## UT 覆盖（`ut/op_host/arch35/test_gru_block_cell_tiling.cpp`）

评审报告 `log/gru_block_cell_repo_compare_review_20260921.md` [D1] 的 P1-P8 属性测试：

- **决策镜像全字段比对**：`MirrorDecision()` 独立复算 host `ComputeLayoutDecision`
  的全部决策量，对 1260+ 形状组合逐字段断言（公式漂移即失败）
- **P2-P8 属性**：L0C 不越界 / 容量 gate 自洽（防 A1 类"决策与验算分叉"）/
  nL0c·kgX·kgH 分形对齐 / mChunk 界 / 商余分核下限 / RowDispatch 双模型行覆盖
  无重叠无留洞
- **支持域边界**：上界由镜像解析求出后二分实测确认（**不写死数值**）
- **UB 扩容阈不可达**：A1 删除 segScratch 路径的定向证据
- **负向 gate**：dtype / rank / 空 tensor / 布局违规 / 维度上界

### 平台容量自适应（重要）

host 决策取 `PlatformCaps`（在线查询 → compileInfo 快照 → 常量兜底，B2）。而 UT
环境的平台信息由仓级框架 `tests/ut/common/tiling_case_executor.cpp:117-119` 的
JSON 模板合成，其中 **`L0C_SIZE` 硬编码 131072（128KB），与真机 GE 运行时查询值
262144（256KB，= `AscendC::TOTAL_L0C_SIZE` for `__NPU_ARCH__==3510`）不一致**。

故 UT 以 `ProbeCaps()` 从 tiling 输出**反推**实测容量（`nSlice → l0bSize`、
`nL0c × 4 × mAligned → l0cSize`、超大 B 的 `coreNumUsed → coreNum`），所有期望值
据反推容量复算 —— 断言在 UT 环境（L0C=128KB → 支持域 Hp≤7024）与真机
（L0C=256KB → Hp≤6896）**同时成立**。

## 运行产物

结果 CSV / 日志 / XPU 端点配置属运行输出，已由 `.gitignore` 排除，归档到仓外
`/home/l00954325/log/`（见 `gru_block_cell_ttk_blackbox_20260921/`）。
