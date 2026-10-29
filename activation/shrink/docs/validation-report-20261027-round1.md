# Shrink 上板验证最终复核报告

- 算子：Shrink（ONNX 风格分段收缩，A5 / Ascend950，arch35）
- 本轮配置：mode=validate，device 6，strict_a5=true，run_large_case=false，gpu_enabled=false，performance.enabled=false，cross_check.scope=off
- 证据根目录：`/data/z00825222/CannbotHarness/ascendc-operator-validation/validation-runs/shrink-20261027-111500`（下文路径均相对于此目录）
- 复核输入：`artifacts/full-input.json`（静态 17 条与上板 66 条原始发现）、各节点分支、原始 TTK CSV/日志、ST 评审证据、reviewed-snapshot、任务与源码快照

## 结论

复核已完成，交付四件产物。语义结论是**发现缺陷**：确认 4 项算子代码问题（P1）与 18 项资料/测试/复核问题（P2），上板覆盖为**部分**（Large、Torch/TF、性能与跨厂家/GPU 对比未执行或不受支持），没有把未执行写成通过。

上板的主要事实是：aclnn 常规 508 条、Kernel 常规 503 条、GEIR 四模式各 46 条、确定性 47 条都取得了真实 TTK 结果；除 Kernel 8 条零元素用例被判 `INVALID_TILING` 外没有数值比较失败，异常用例里唯一被确认的“行为不符”是 aclnn 首段接受了文档外的 `int32` lambd。

需要优先处理的三件事：

1. 零元素输入在 Kernel/GEIR 入口不可用。tiling 在 `totalIdx=0` 时算出 `blockDim=0`，TTK 直接判 `INVALID_TILING`，但 aclnnShrink 文档声明 self/out 支持空 Tensor（见 **FR-01**）。
2. `aclnnShrinkGetWorkspaceSize` 没有校验 lambd 的标量 dtype（bias 同样未校验，但错误表未把 bias 列入 161002）。文档明确承诺“lambd 数据类型不在支持范围”返回 161002，实测 `int32` lambd=907 被接受并执行成功（见 **FR-02**）。
3. OpDef 没把 lambd/bias 声明为可选属性，与 REG_OP 的默认值以及安装包的 `required/无默认值` 记录三处不一致，省略属性的消费路径存在语义冲突（见 **FR-03**）。

## 一、执行与交付概况

静态子工作流完成 89 项检查并交付 17 条原发现，但 `static-precommit` 失败（trailing-whitespace、end-of-file-fixer、clang-format、oat-check 四类 hook 返回 1），父工作流因此把 `static` 汇总为 FAILED；静态报告自身的 `report_quality_status` 为 NEEDS_REVISION、`coverage_status` 为 PARTIAL。

上板子工作流的核心验证节点都完成了真实 TTK 执行，但两个准备节点失败并形成级联：

- `a5-package-install` 在共享库校验阶段报 `undefined symbol: aclsysGetVersionNum`（安装脚本未先加载 `libascendcl.so`），未产出 `package-install.json`。
- `a5-input-prepare` 因缺少该文件报 `FileNotFoundError` 而失败。

后续执行节点复用了 ST 自验证用 `LD_PRELOAD` 重装的同一 `.run` 包，并自行准备输入，所以 5 条验证通路仍然跑通；但 board 子工作流没有产出聚合报告（`subgraphs.board.report` 为空），父工作流把 `board` 汇总为 FAILED。这是准备/环境链问题，不是算子问题，也不是“全部验证失败”。

本轮真正执行的路由：

- aclnn 精度（L0+L1 regular）、aclnn 确定性（L0，`--dl 1 --run 10`）
- Kernel L0/L1（`-c -d -b=release`，带 `op_debug_config=oom`）
- GEIR L0 四模式（source/binary × const/dynamic）
- L2 异常：aclnn、Kernel（含补齐属性的执行投影）、GEIR source-const / source-dynamic
- Host UT 与两个 aclnn 样例、InferShape/Tiling 静态异常核对、静态检查

未执行或不受支持：Large 用例、Torch eager/graph、TensorFlow、性能、跨厂家三方与 GPU 比较。Torch/TF 属于算子未提供对应框架接口，按 OPERATOR_UNSUPPORTED 记录；其余属于本轮配置未启用。

## 二、已确认的算子代码问题（P1）

**FR-01 零元素 Tiling 退化，Kernel 空 Tensor 用例全部 INVALID_TILING。** `ShrinkTilingFunc` 对 `totalIdx=0` 没有短路：`blockFactor=CeilDiv(0,coreNum)=0`、`usedCoreNum=CeilDiv(0,0)=0`，随后 `SetBlockDim(0)`，`CalcUbFactor` 也为 0。Kernel L0 的 `Shrink_L0_empty_030..033` 与 L1 的 `Shrink_L1_empty_177..180` 在 dyn/cst/bin 三模式实测 `BlockDim: 0`、Tiling Data 全 0，被 TTK 判 `INVALID_TILING`，根本没有启动设备。aclnn 文档声明 self/out 支持空 Tensor，InferShape 也为空 shape 专设传播，同仓 `hard_shrink` 对空输入短路置 1 个 block，说明应有早退。建议在 tiling 对 `totalIdx==0` 返回 `blockDim=1` 且 `totalNum/blockFactor=0`，再复跑这 8 条。

**FR-02 aclnn 首段未校验 lambd 的标量 dtype。** 文档（`docs/aclnnShrink.md:101`、`:176`）把 lambd 的数据类型限定为 FLOAT，并把“lambd 数据类型不在支持范围”列为 161002；实现只对 self/out 做 `CheckDtypeValid`，lambd 直接 `ToFloat()`。L2 用例 `aclnnShrink_L2_exc_constraint_010` 用 `scalar_dtypes=(int32,float32)`、lambd=907 在 device 6 执行成功并取得 `cross_check(torch)` PASS，日志明确打印 `Dtype: ('int32','float32')`。这是文档承诺的首段拒绝缺失，不是单纯的文档过宽；bias 的标量 dtype 同样未校验，但错误表没有把 bias 列入 161002，bias 侧的拒绝义务未建立，按资料缺失/GAP 处理。建议补 lambd 的 scalar dtype 校验并返回 161002；bias 是否同样拒绝需先明确文档。

**FR-03 OpDef 缺少可选属性声明。** `shrink_def.cpp:39-40` 只写 `.Attr("lambd").Float(0.5f)` / `.Attr("bias").Float(0.0f)`，没有 `AttrType(OPTIONAL)`；`shrink_proto.h:46-47` 用 `.ATTR` 声明带默认值的可选属性；安装包的 `aic-ascend950-ops-info.json` 又把两者记为 `paramType=required`、无 `defaultValue`。常规构图与 aclnn 总会显式传属性，所以尚未观察到失败，但以 ops-info 为准省略属性时 tiling 的 `GetAttrPointer` 会拿到空指针并 `GRAPH_FAILED`。建议在 OpDef 显式声明可选属性，或统一三处语义。

**FR-04 TilingKey 编码运算 dtype。** `shrink_tiling_key.h:24-30` 用 `ASCENDC_TPL_DATATYPE_DECL(D_T_X, ... ASCENDC_TPL_INPUT(0))` 把 fp16/fp32 直接编码进 TilingKey，违反 `ascendc-op-conventions.md` 条例 1（TilingKey 只编码整型调度维度，dtype 由 def 注入），同仓 `hard_shrink`/`relu6` 已按规范改造。当前 4 组实例派发完整，没有观察到数值或派发错误，影响主要是组合数与维护成本。

## 三、资料、测试与复核问题（P2）

资料一致性：

- **FR-05** README 参数表按“输入—属性—输出”重排为 input_x、lambd、bias、output_y，与 `shrink_def.cpp`/`shrink_proto.h` 的 input_x、output_y、lambd、bias 不同，违反 README 模板“保持源码定义顺序”的要求。
- **FR-06** 负 lambd 的语义在 README（内部钳位为 0）与 aclnnShrink 文档/op_api（返回 161002）之间冲突，且两份资料都没写适用通路；aclnn `constraint_012` 实测拒绝，Kernel tiling 实测钳位。
- **FR-07** aclnnShrink 第一段 161001 错误行漏了 bias 空指针；`op_api` 的 `CheckNotNull` 对 bias 做空指针拒绝，`constraint_013` 实测返回 161001。
- **FR-08/FR-09** aclnnShrink 文档没有声明 self 与 out 的 dtype 联合约束，也没有给“格式不合法/格式不一致”的错误码；`format_003/006` 只能按未指定码设计，实测由 `CheckFormat` 返回 161002 属实现行为。
- **FR-10/FR-11** 公开资料没有声明秩域与动态 shape 标记 `-1/-2` 的语义。秩 9 的“未拒绝”观察保留为 GAP，因为拒绝义务只出现在 ST 参考表里，算子公开资料和 OpDef 都没有秩上限。
- **FR-22** REG_OP 原型输出注释写 `y:`，代码声明是 `.OUTPUT(output_y, ...)`。
- **FR-19** aclnnShrink 调用示例把 lambd/bias 注释成 `aclTensor`，与参数表的 `aclScalar*` 和代码里的 `aclCreateScalar` 不一致。

样例与 Host 测试：

- **FR-12** `tests/ut/op_host` 只有 CMakeLists.txt，官方 `--ophost` UT 构建成功但运行 0 个用例，InferShape 在官方 UT 通路没有回归保护。
- **FR-13** 两个 aclnn 样例都把 `deviceId` 硬编码为 0，本次必须用 `ASCEND_RT_VISIBLE_DEVICES=6` 才能落到物理 6，样例本身没有设备选择方式。
- **FR-14** README 调用说明只有样例文件链接，没有编译/运行命令、私有包依赖与 soc 参数。
- **FR-20** 样例在 `aclCreateScalar` 失败时通过 `CHECK_RET(..., return ret)` 返回上一处成功码 0，失败被当作成功退出。

Golden 与用例材料：

- **FR-15** 交付 Golden 在 ST 记录之后被作者会话修改：`golden.py` 摘要由 b717… 变为 e9c31d42…，`AclnnShrinkReference.__call__` 从 `**kwargs` 取 `self` 改为显式声明 `self` 形参，数学未变；但 `self-validation-report.md`/`self-validation-repairs.md` 仍写旧版并称“未修改 Golden”。aclnn 508 条比较用的是修正后参考，数值结论不受影响，报告需要同步更正。
- **FR-16** Kernel L2 冻结用例 12 行中 10 行省略 lambd/bias，TTK 不回落到 proto 默认值，直接执行时 8 行编译失败、4 行 SKIP，执行节点必须另做 `L2-attr-defaults` 投影才拿到阶段结果。
- **FR-17** GEIR 异常投影把输出 dtype 固定为 `DT_UNDEFINED`，输出 shape 由 GE infershape 重推，导致以输出描述符为突变点的 5 条用例只能 `SUPPRESSED/SKIP`。
- **FR-18** 独立 ST 评审证据生成于 11:22-11:25，最终 CSV 在 11:39 重生成（aclnn L2 13→15 行、kernel 移除 dimval_010）。新增/修改行只经作者自检、L2 单突变审计与冻结自检，没有独立复审；多条旧评审结论已因此过期（见 `finding_decisions` 的 DISPUTED 项）。
- **FR-21** 交付文件未通过仓库 pre-commit：4 个 CMakeLists.txt 行尾空格、9 个文件缺末尾换行、`op_api/shrink.cpp:25/28` 注释空格、`framework/CMakeLists.txt` 与 `tests/assets/golden.py:9` 的许可证头文本不合 OAT。

## 四、上板结果与逐通路判断

**aclnn 精度。** L0 47 条 + L1 461 条共 508 行全部 `precision_status=PASS`，每行 `xpu_metrics` 为 torch/AclnnShrinkTestSpec PASS，没有 `golden_api=disable` 或放宽容差。498 行有实际比较（260 行走 mare 比值、238 行走小值域 path B-2），10 条零元素用例（`aclnnShrink_L0_empty_026..030`、`aclnnShrink_L1_empty_142..146`）只有 `{standard:cross_check,pass:true}` 的空比较，不能算数值证据。Large 66 条未执行。

**Kernel 精度。** L0 46 + L1 457 共 503 行，`-c -d -b=release` 三模式齐全；495 条可执行行三模式 `cross_check` 全部 PASS，`op_debug_config=oom` 下 oob 均 OK。8 条零元素用例三模式 `INVALID_TILING`、未启动设备、无三方比较，属失败而非通过（FR-01）。Large 68 条未执行。

**GEIR。** source-const、source-dynamic、binary-const、binary-dynamic 各 46 条，合计 184 行；每模式 42 条有测量比较 PASS、4 条空 Tensor 只有 `output[0] empty from GE` 的 100% 空比较。两次外部 SIGKILL 的批次（33+13、24+22）以身份不重叠续跑补齐，冒烟与失败 attempt 未计入。动态 shape/rank 描述（29 条 unknown_dims、8 条 unknown_rank、9 条 concrete）确实执行；但 TTK 每个用例重新 `new Session + AddGraph + RunGraph`，**同图/Session 复用能力未建立，记为 GAP**，不能用独立用例 PASS 认证 shape 变化下的图复用。GEIR 图里只有 Shrink 单算子，没有 Cast 组合；aclnn 路径的 `l0op::Cast` 属接口实现，不是图内 Cast 组合声明。

**确定性。** aclnn L0 47 条在 `--dl 1 --run 10` 下 `deterministic_status` 47/47 PASS，日志 47 条“MD5 consistent across 10 runs”、0 条 mismatch；其中 42 条有实际输出字节，5 条零元素只对空输出取 MD5，不能作为位级重复证据。Large 5 条未执行。

**L2 异常。** 按“受控拒绝 / 拒绝义务未知 / 缺陷”分开记录：

- aclnn 15 条：14 条受控拒绝，其中 11 条命中公开错误码（self/out dtype、shape、self/out/lambd 空指针、lambd 负值与 -inf → 161001/161002），3 条在文档未给码的场景下观察到受控拒绝（`format_003`/`format_006` 由 `CheckFormat` 返回 161002、`constraint_013` bias 空指针返回 161001）。`aclnnShrink_L2_exc_constraint_010` 被接受并 cross_check PASS，与文档 161002 相反，是 FR-02 的上板证据。CSV 里 14 条 `precision_status=FAIL` 是 TTK 对“调用被拒绝、无输出可比”的表示，不是数值失败。
- Kernel 12 条（冻结 CSV 与属性投影是同一批身份，不重复计数）：`dtype_001`/`constraint_002`（输入 dtype 越界）、`shape_007`/`constraint_010`（shape size mismatch）、`missing_008`/`missing_009`（E80001 必选参数缺失）共 6 条为受控拒绝；`format_003`/`format_006`/`constraint_012`（格式）与 `dtype_004`/`dtype_005`/`constraint_011`（输出 dtype）共 6 条被接受，其中 3 条在 profiling 阶段报 `VEC_ERROR`。Kernel 入口是否必须拒绝输出侧非法描述符没有公开依据，这 6 条统一记 GAP，既不判通过也不判缺陷。
- GEIR 24 个（用例×模式）组合：22 个有终态、2 个（shape_007）无终态。`constraint_002` 两模式以 `EZ3002` 受控拒绝（bool 不在 DT_FLOAT16/DT_FLOAT 集合）；`missing_008` 两模式是 `E19999` 图结构错误（缺 Data 节点），不是算子参数拒绝；其余 9 条×2 模式为 `SUPPRESSED/SKIP`，拒绝义务未知，记 GAP。shape_007 约 2.9GB，两模式分别 3300s+/1200s/900s 超时，无设备执行证据。

**Torch / TensorFlow。** 交付范围内没有对应框架接口：源树无 `torch_extension`，安装包只有 aclnn/REG_OP，`torch_npu` 未导出 shrink，也没有 TF 绑定。torch 的单例冒烟在用例校验阶段 `API_PARSE_FAIL`，没有最终结果 CSV；52/52/56 条源用例均未执行。按 OPERATOR_UNSUPPORTED 记录。

**性能。** 未启用，没有 NPU/GPU 时延，无法计算 `ratio = GPU latency / NPU latency`；本报告不给出比值或达标结论。

## 五、未执行、GAP 与证据缺口

- Large 用例全部未执行：aclnn 66、Kernel 68、GEIR 10、determinism 5；ST 自验证阶段也未执行 Kernel Large 10（与 Kernel 68 的 L0 部分重合）与 aclnn L0 全部 52 条（其中 regular 47 条后来由 a5-aclnn 补齐）。均记 NOT_EXECUTED 或在后续通路补齐，不计通过。
- GEIR 异常 shape_007 两模式无终态；GEIR 异常的 binary-const/binary-dynamic 两模式未执行。
- Kernel 输出 dtype/格式非法用例被接受且部分出现 `VEC_ERROR`，归因未决（见 route_results 的 kernel L2 项）。
- aclnn 精度批 10 条、GEIR 每模式 4 条、determinism 5 条只有空输出/空比较，不扩展为数值或位级证据。
- aclnn 模式没有 OOB 探针，控制台 `Memory check` 的 FAIL/UNKNOWN 是 TTK 展示口径，不能作为算子越界结论；Kernel 的 8 条空用例也未启动设备，不能声称内存越界检查覆盖空输入。
- 无 architecture-scope 诊断（`full-input.diagnostics` 为空），没有范围过滤/审计失败可报告。
- Golden 与 third_party 共用 `_shrink_where`，并把 lambd/bias cast 到输入 dtype 以对齐内核；README 未规定 fp16 阈值比较精度。参考来源合规（torch 组合、无直接竞品），但该参考不独立于实现语义。复核全部 L0/L1 用例后，未发现非零阈值恰好相等（`x==±lambd`）的场景；精确相等只出现在 lambd=0 与输入 0（如 `Shrink_L1_228`、`aclnnShrink_L0_018/019`），不涉及 fp16 阈值 cast 的舍入翻转。该风险记为方法学 GAP，本轮没有证据表明它改变了判定。

## 六、ST 生成、评审与自验证

ST 自验证完成了 Kernel L0 输入准备 46/46（首轮 27 条因属性省略编译失败，补默认值后重跑 27/27）、Kernel 冒烟 PASS，以及 aclnn 冒烟的真实执行。aclnn 冒烟当时因三方参考 `KeyError: 'self'` 停在 `GOLDEN_FAILURE`，原始 FAIL 保留；该问题（SV-001）后来由作者会话在 12:06:37 修正参考签名而解决，本轮 aclnn 508 条比较使用的是修正后的参考。

SV-002（属性省略无法编译）在 L0/L1 已通过补默认值修复，但修复只覆盖这两级：冻结 Kernel L2 仍有 10 行省略属性、无法直接执行，实际依赖执行节点的投影；因此“省略取默认值”机制仍没有成功执行见证，保留在 **FR-16**。

本次复核对照 reviewed-snapshot 检查了 ST 评审的覆盖关系：评审证据早于最终 CSV 重生成，因此 `ST-DTYPE-ERRCODE-001`、`F-DECL-01/02/03/04`、`SR-FMT-01/02/03`、`STIMPL-001`、`VALUES-ORACLE-001/002`、`shape-layout F1/F2` 等条目的原始结论多数已不适用于最终用例集（期望码已改为 161002、补入 lambd 空指针、移除 dimval_010、加入次正规数与 ±inf、补入 loop 边界行）。这些条目在 `finding_decisions` 中标为 DISPUTED 并写明当前 CSV 证据，**未把它们当作已修复缺陷再次上报**；保留的未决项是：最终新增行未获独立复审（**FR-18**），以及部分配置的整轮/末轮无尾块与容量边界（2147483646、4294967295/6/7 等）仍无见证。

ST 修复与用例变化属于执行历史：Kernel L0/L1 补默认值并重跑、aclnn L2 由 13 行扩到 15 行、kernel 移除无依据的 rank-0 拒绝行、golden 参考签名修正，均有原始 CSV/日志/sidecar 证据，未改被测源码。

## 七、源码与环境变化

- 本轮唯一源码树变化是 `source/activation/shrink/tests/assets/golden.py`：`source-changes.json` 记录摘要由 b717… 变为 e9c31d42…，内容仅为 `AclnnShrinkReference` 的形参绑定（`def __call__(_impl, self, lambd=0.5, bias=0.0, out=None, **kwargs)`），`_shrink_where` 的数学未变。来源是 opencode 的作者/构建会话 `ses_e84ca4fefffe49SUq56Mr1by54`（标题“ops-nn同步CANN主仓代码rebase至新建Shrink分支并提交远端”）在 12:06:37 的 edit，不是验证执行 Agent 越权改 Golden。影响是 ST 报告溯源过时（**FR-15**）；不改变 aclnn 508 条的数值比较成立性。
- `a5-package-install` 的环境问题（`aclsysGetVersionNum` 未解析）通过 `LD_PRELOAD=$ASCEND_HOME_PATH/lib64/libascendcl.so` 重装同一 `.run` 包解决；这是安装脚本校验顺序问题，不是包内缺符号，也未修改安装包或 TTK。
- cross_check 端点：用户默认 `127.0.0.1:9096` 不可用，改用任务私有 `runtime-evidence/st-design/xpu/ttk.conf.yaml` 绑定的本地 xpu-server 29741（provider=torch，`--devices cpu`）；未改 Golden、比较判据或容差。
- GEIR 两次外部 SIGKILL 与一次残留 serve 子进程已按记录处理并续跑；根因未确认，未归因算子。aclnn/Kernel/GEIR 的 smoke、失败 attempt 与最终批次分目录保存，未合并计数。

## 八、复核方法与说明

本报告没有依赖任何单一聚合报告：直接读取了各节点分支、原始 TTK CSV 与日志、ST 评审证据、reviewed-snapshot、source-changes 与相关源码，并独立复算了空 Tensor tiling、L2 用例的错误码/阶段、核内循环边界谓词与容量边界见证。对 83 条原始发现逐条给出 SUPPORTED/DISPUTED（43/40），并把所有证据冲突与残余 GAP 留在 `full-review.json` 的 `conflicts` 与 `final-report.json` 的 `diagnostics` 中。

`report_quality_status=PASS` 只表示本复核与四件交付完整、结论有原始证据支撑；`finding_status=ISSUES_FOUND` 与 `coverage_status=PARTIAL` 分别表示确认了缺陷、且仍有未执行/未取证范围。两者不互相抵消。


<!-- execution-counts:begin -->
## 执行与精度比较统计

以下按原始 CSV 和执行模式统计。提交记录数不等于独立用例数；原始 PASS 不代表完成有效精度比较；重试或不同模式的同名用例不自动合并，也不据此计算通过率。

| 节点 / CSV / 模式 | 提交 | 到达 | 未到达 | 执行未知 | 比较完成 | 比较通过 | 比较失败 | 比较缺口 | 空输出或无度量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a5-aclnn / runtime-evidence/a5/results/a5-aclnn/L0-batch/20261027-180710-c1a98594/L0.csv / precision | 47 | 47 | 0 | 0 | 42 | 42 | 0 | 0 | 5 |
| a5-aclnn / runtime-evidence/a5/results/a5-aclnn/L1-batch/20261027-180916-8c2f4eea/L1.csv / precision | 461 | 461 | 0 | 0 | 456 | 456 | 0 | 0 | 5 |
| a5-determinism / runtime-evidence/a5/results/a5-determinism/L0-batch/20261027-210646-ed50a3ff/L0.csv / precision | 47 | 47 | 0 | 0 | 42 | 42 | 0 | 0 | 5 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/aclnn/L2-batch/20261027-185859-9ca6b2a6/L2.csv / precision | 15 | 15 | 0 | 0 | 1 | 1 | 0 | 14 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/kernel/L2-batch/20261027-190125-256d9a53/L2.csv / bin_precision | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 12 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/kernel/L2-batch/20261027-190125-256d9a53/L2.csv / cst_precision | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 12 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/kernel/L2-batch/20261027-190125-256d9a53/L2.csv / dyn_precision | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 12 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/kernel/L2-attr-defaults-batch/20261027-190411-470665ce/L2.csv / bin_precision | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 12 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/kernel/L2-attr-defaults-batch/20261027-190411-470665ce/L2.csv / cst_precision | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 12 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/kernel/L2-attr-defaults-batch/20261027-190411-470665ce/L2.csv / dyn_precision | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 12 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/geir/source-const/L2-batch/20261027-191134-dd43b2b3/L2.csv / cst_precision | 6 | 5 | 1 | 0 | 0 | 0 | 0 | 5 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/geir/source-const/L2-batch-A/20261027-201308-830c30ed/L2.csv / cst_precision | 4 | 3 | 1 | 0 | 0 | 0 | 0 | 3 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/geir/source-const/L2-batch-B2/20261027-203425-1cfb3ce0/L2.csv / cst_precision | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/geir/source-dynamic/L2-batch-D1/20261027-203643-2fd29679/L2.csv / dyn_precision | 6 | 5 | 1 | 0 | 0 | 0 | 0 | 5 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/geir/source-dynamic/L2-batch-A/20261027-204333-59b56e77/L2.csv / dyn_precision | 4 | 3 | 1 | 0 | 0 | 0 | 0 | 3 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/geir/source-dynamic/L2-batch-B2/20261027-204519-ee950786/L2.csv / dyn_precision | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| a5-geir / runtime-evidence/a5/results/a5-geir/source-const/L0-batch/20261027-140006-90de78fa/L0.csv / cst_precision | 33 | 33 | 0 | 0 | 29 | 29 | 0 | 0 | 4 |
| a5-geir / runtime-evidence/a5/results/a5-geir/source-const/L0-batch/20261027-144218-6697ea85/L0.csv / cst_precision | 13 | 13 | 0 | 0 | 13 | 13 | 0 | 0 | 0 |
| a5-geir / runtime-evidence/a5/results/a5-geir/source-dynamic/L0-batch/20261027-145748-2cb273a3/L0.csv / dyn_precision | 46 | 46 | 0 | 0 | 42 | 42 | 0 | 0 | 4 |
| a5-geir / runtime-evidence/a5/results/a5-geir/binary-const/L0-batch/20261027-154242-edb82bc8/L0.csv / cst_bin_precision | 24 | 24 | 0 | 0 | 24 | 24 | 0 | 0 | 0 |
| a5-geir / runtime-evidence/a5/results/a5-geir/binary-const/L0-batch/20261027-163802-24c5b7e5/L0.csv / cst_bin_precision | 22 | 22 | 0 | 0 | 18 | 18 | 0 | 0 | 4 |
| a5-geir / runtime-evidence/a5/results/a5-geir/binary-dynamic/L0-batch/20261027-170711-f8cb3808/L0.csv / dyn_bin_precision | 46 | 46 | 0 | 0 | 42 | 42 | 0 | 0 | 4 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L0-batch/20261027-121816-f4840878/L0.csv / bin_precision | 46 | 46 | 0 | 0 | 42 | 42 | 0 | 4 | 0 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L0-batch/20261027-121816-f4840878/L0.csv / cst_precision | 46 | 46 | 0 | 0 | 42 | 42 | 0 | 4 | 0 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L0-batch/20261027-121816-f4840878/L0.csv / dyn_precision | 46 | 46 | 0 | 0 | 42 | 42 | 0 | 4 | 0 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L1-batch/20261027-123013-f4c427d1/L1.csv / bin_precision | 457 | 457 | 0 | 0 | 453 | 453 | 0 | 4 | 0 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L1-batch/20261027-123013-f4c427d1/L1.csv / cst_precision | 457 | 457 | 0 | 0 | 453 | 453 | 0 | 4 | 0 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L1-batch/20261027-123013-f4c427d1/L1.csv / dyn_precision | 457 | 457 | 0 | 0 | 453 | 453 | 0 | 4 | 0 |

节点 a5-aclnn 执行状态：SUCCESS；精度与覆盖见上表，不能由节点成功推导用例通过。

节点 a5-determinism 执行状态：SUCCESS；精度与覆盖见上表，不能由节点成功推导用例通过。

节点 a5-exceptions 执行状态：SUCCESS；精度与覆盖见上表，不能由节点成功推导用例通过。

节点 a5-geir 执行状态：SUCCESS；精度与覆盖见上表，不能由节点成功推导用例通过。

节点 a5-kernel 执行状态：SUCCESS；精度与覆盖见上表，不能由节点成功推导用例通过。

节点 a5-tf-route 执行状态：OPERATOR_UNSUPPORTED；精度与覆盖见上表，不能由节点成功推导用例通过。

节点 a5-torch-graph 执行状态：OPERATOR_UNSUPPORTED；精度与覆盖见上表，不能由节点成功推导用例通过。

节点 a5-torch-route 执行状态：OPERATOR_UNSUPPORTED；精度与覆盖见上表，不能由节点成功推导用例通过。


<!-- execution-counts:end -->


<!-- performance:begin -->
## 性能专题

ratio = GPU 耗时 / NPU 耗时；越大越好。低于 1 时，NPU 耗时为 GPU 的 1/ratio 倍。统计仅覆盖有效配对用例，其余已测耗时仍保留，不作为功能通过或失败的门槛。

未执行：用户未启用性能节点。

<!-- performance:end -->
