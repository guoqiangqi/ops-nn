# Shrink 本轮验证最终复核报告

## 总体结论

本轮复核已完成，结论是“执行基本完成、交付存在需要修订的问题”。静态 89 项检查、ACLNN 480 行、Kernel 495 行（Const/Dynamic/Release-Binary 三模式）、GEIR 39 例（source/binary × const/dynamic 四模式）、57 条负例用例-模式与 25 行确定性结果，均直接读取原始 TTK CSV、receipt 与日志重新核对，未使用节点自述代替结果。正常路径没有发现已确认的数值精度错误，但确认 3 个 P1 与 10 个 P2；Large 146 条、Torch/TF 通路、GEIR 的 4 条超时负例以及 ST 修复后用例的独立复审仍未覆盖。

需要强调的证据边界：大量“PASS”行只有 `pass=True`，没有 mare/mere/rmse 数值。ACLNN 480 行中 222 行、Kernel 495 行中 284 行、GEIR 156 条模式结果中 101 条属于这种情况；另有 ACLNN 6 行、Kernel 8 行、GEIR 每模式 4 条零元素记录只写 `100%`。按输入区间与 lambd 归类，506 条无指标行中约 316 条输入整体落在死区（输出恒 0，例如 `Shrink_L0_004` 的 lambd=100、输入 0.001–0.01），138 条为 ±inf/NaN 输入。这些行能证明“执行完成、TTK 判 pass”，不能作为数值一致性的量级证据；节点摘要中的“全部 PASS、第三方比较通过”超出了证据。

## 主要问题

### P1：aclnnShrink 未落实 self/out dtype 一致性的公开契约

`docs/aclnnShrink.md:120` 要求 out 的 dtype 与 self 一致，`:182` 把“self 和 out 的 dtype 不一致”列为第一段接口返回 161002 的非法场景；`README.md:58` 也声明 output_y 与 input_x 的 dtype 相同。但 `op_api/aclnn_shrink.cpp:32-45` 只分别检查 self、out 是否在 {FLOAT, FLOAT16} 内，`CheckParams:86-96` 没有同型比较，`:113-123` 无条件按 out dtype 执行 Cast 后 ViewCopy。实测负例 `aclnnShrink_L2_exc_constraint_011`（self=float32、out=float16）第一段接口返回成功并执行，cross_check `rmse=3.15>1.5` 判失败。仓内 UT `tests/ut/op_api/test_aclnn_shrink.cpp:58-70` 的 case_3/case_4 反而断言该组合 `ACL_SUCCESS`，说明实现与 UT 共同偏离公开文档。若产品确认允许异型输出，则需要同步修正文档错误码表与 UT 并说明精度语义（性质变为资料问题）；否则应在 `CheckDtypeValid` 增加相等校验。该问题在 `static/CODE.03/1`、`static/DOC.03/1`、`static/GEIR.07/1`、`board/a5-exceptions/F1`、多个 ST 评审分支与 Host 探针中重复出现，本报告合并计一次。

### P1：Kernel GM 搬运误用 DataCopyPad+DataCopyParams

`op_kernel/arch35/shrink.h:124` 与 `:136` 两处 GM 搬运以 4 元素花括号实参调用 DataCopyPad。按 CANN 9.3.0 `kernel_struct_data_copy.h:206-230`，`DataCopyExtParams` 是 5 参构造（rsv 无默认值），4 元素列表只能匹配 `:63-73` 的 `DataCopyParams`（blockLen 为 uint16），即实际组合是 A5/A6 硬约束明确禁止的 `DataCopyPad+DataCopyParams`。当前 tiling 将单次搬运限制在 65535 字节内、blockCount=1、stride=0，495 行上板精度与内存越界检查均 OK，未观察到数据错误；风险是 blockLen 落在 uint16 字段，一旦规模或 stride 变化会静默截断/少搬。建议改用 `DataCopyExtParams`（显式 rsv=0）并以 uint32 传字节数。

### P1：InferShape 失败路径缺少可行动诊断

`op_host/shrink_infershape.cpp:30-33、38-40、46-48` 三处空指针分支直接 `return ge::GRAPH_FAILED`，没有 OP_LOGE/OP_LOGW 或错误码。Host 回调探针（INFO 级）只能看到通用失败。拒绝本身正确，但用户无法区分输入 shape 缺失、输出 shape 缺失或其他推断失败；建议补带算子名与参数名的错误日志。

### P2：秩 9 输入在 Kernel BIN 路径被接受执行

`README.md:80` 声明 ND 输入支持秩 0 至 8。Kernel 负例 `Shrink_L2_exc_constraint_010`（shape=(1,1,1,1,1,1,1,1,1)）在 DYN/CST 被 ASCEND C 编译期 `para_check` 以 E80012（max_value=8）拒绝，但 BIN 模式命中预编译 kernel 并执行：`bin_tiling_data` 显示 totalNum=1、blockDim=1、OOB OK，golden 比较被 SUPPRESSED；aclnn 的 `aclnnShrink_L2_exc_constraint_020` 同样被接受执行。算子 tiling 本身未读取 `GetDimNum()`。归因在“算子缺秩校验”与“BIN 复用绕过编译期检查”之间尚未确定，建议 tiling 显式校验秩上限并统一各通路行为。

### P2：三方参考与 golden 共用同一实现，参考不独立

`tests/assets/golden.py:73-141` 中 kernel golden、aclnn golden、`ShrinkKernelReference`、`AclnnShrinkReference` 全部调用同一个 `_shrink_where`。因此三个通路的 cross_check 第三方误差恒为 0（CSV `small_err_cnt_third=0`），“三方比较”实际退化为设备与同一份公式实现的比较，无法发现 golden 对公开公式的偏差。本轮未发现数值差异，但参考独立性不足；建议补一个写法独立的 torch 标杆，或明确记录第三方仅作重复校验。

### P2：GEIR 负例与动态投影改变用例语义

GEIR 描述符把 `dtype_004/005` 的 out dtype 写成 `DT_UNDEFINED`、`missing_009` 的 outputs 写为 `[null]`，`shape_007/constraint_011` 的声明输出被算子推断覆盖；因此 out dtype/shape 类负例在 source-const/source-dynamic 各 3 条（共 6 条用例-模式）没有被实际检验。动态投影把 8 行写成 unknown-rank `[[-2]]`，其中含 rank-0 的 `Shrink_L0_002/022/bound_043` 与空张量 `empty_030`，动态模式无法区分标量与空张量。另外，设计侧 GEIR 伴生 CSV 把 30/47 行的 `output_shape_unknown_indexes` 由源用例的 `()` 改成 `(0,)`，与“输出形状恒等于输入形状”的冻结语义冲突（本轮执行使用共享投影，未受影响）。建议明确这些负例在 GEIR 不适用或改写投影，并用共享工具重新生成伴生 CSV。

### P2：ST 最终用例在评审后被修改且未复审

独立评审清单对应快照为 aclnn L0/L1/L2=32/522/19、kernel=38/515/11；最终冻结用例为 aclnn 30/522（其中 1 个改名）/24、kernel 47/514（编号重排）/11。`st-design-review` 分支 `quality_status=NEEDS_REVISION`，`review_scope` 明示“作者修复后的最终用例未复审”，24 条作者修复记录全部 `independently_reviewed=false`（17 REPAIRED、7 UNRESOLVED）。复核还发现记录与文件相反：aclnn L2 新增秩 9 行 `constraint_020`、dtype 行已改为 `ACLNN_ERR_PARAM_INVALID`，却仍标 UNRESOLVED；`values-nan-expectation` 标 REPAIRED 但公开文档仍无 NaN 语义；shape-layout 的 F1/F3 同一 ID 同时出现 REPAIRED 与 UNRESOLVED。独立 Checklist 因此不能代表最终用例，建议对最终用例重跑评审或至少逐行复核改动，并修正修复记录。

### P2：公开文档缺秩上限、-1/-2 语义与容量上限

`README.md:80` 声明秩 0 至 8、空 Tensor 与 -1/-2 按输入透传；`docs/aclnnShrink.md` 的 self/out “维度(shape)”列只写“-”，未声明秩上界、-1/-2 语义、单维长度/元素总数/字节容量上限，返回码表也没有秩越界条目。同一 9 维输入在 aclnn 被接受、Kernel DYN/CST 被拒绝、BIN 被接受，调用方无法从接口文档判断合法性与期望错误码。建议补齐文档并统一通路。

### P2：公开资料未定义 NaN/±inf 语义

文档全文未提 NaN、±inf 或 lambd/bias 非有限值；`golden.py:73-82` 对 NaN 输入两侧比较均为假、输出 0，并在注释中称为与 arch35 内核对齐。最终用例中两接口都有 NaN 输入行但没有 NaN 标量，aclnn L2 新增的 `constraint_022`（lambd=+inf）、`023`（bias=+inf）、`024`（bias=-inf）仍只能标 `ERROR_CODE_UNSPECIFIED`，`021` 的 lambd=-inf 按“lambd 负数”规则标 161002。建议在文档定义 NaN/±inf 输出语义，并据此补 oracle 与标量用例。

### P2：aclnnShrink.md 内嵌调用示例未同步修复

文档 `:330/:333` 仍把 aclScalar 注释为 aclTensor，`:332/:335` 的 `CHECK_RET(lambd/bias != nullptr, return ret)` 在创建失败时以 ret=0（上一步成功值）返回，示例会以成功码退出且不执行计算；仓内 `examples/test_aclnn_shrink.cpp:101-106` 已改为打印错误并 return 1。建议同步文档示例。

### P2：ST 覆盖仍缺 NaN/-0.0 标量、Kernel 次正规、混合特殊值与超大边界采样

最终用例中两接口 lambd/bias 都没有 NaN 标量，也没有 -0.0 标量（+0.0 已有大量）；Kernel 没有以单点输入保证 self 恰等于有限正 lambd 的见证（aclnn 已有 5 行 lambd=0.5 等值），最小量级只到最小正规数 1.1754943508e-38，无次正规数（aclnn 已有 ±1.4012985e-45）；inf/NaN 行全部是常量填充张量，无同一张量混合特殊值与普通值；超大边界只使用 2147483648 一个点，且相关 Large 行未执行。建议补用例并保持与文档语义一致。

### P2：float("inf") 序列化使 7 条 Kernel L0 行被分类为 EXPLORATORY

`Shrink_L0_003/014/019/empty_030/empty_031/bound_034/bound_042` 的 attributes 以 `float("inf")` 形式序列化，共享分类器 `ast.literal_eval` 解析失败，整行判 EXPLORATORY，标量域统计偏低。smoke 基线不受影响，但覆盖率统计失真；建议生成侧输出可解析的 inf 形式或分类器支持该写法。

## 负例复核结论

57 条负例用例-模式全部读取原始 per-invocation CSV 与日志逐条核对，原记录为 matched 29 / mismatched 1 / gap 27；按“文档是否给出明确拒绝义务”重新分类后为：

- 文档码匹配 17 条：ACLNN 的 dtype/null/shape/format/lambd<0 拒绝，实测返回 161001/161002（如 dtype_001、constraint_008/009、shape_007、format_006、constraint_017）。
- 无文档错误码但有算子依据的受控拒绝 8 条：Kernel 的 invalid dtype（dtype_001、constraint_002）、shape size mismatch（shape_007、constraint_011）、E80001 缺必选参数（missing_008/009），以及 GEIR 的 bool dtype 被 EZ3002 拒绝（constraint_002 两模式）。
- 文档契约不匹配 1 条：`aclnnShrink_L2_exc_constraint_011`（self=fp32/out=fp16）文档承诺 161002，实测接受并 rmse=3.15。
- 未执行 4 条：GEIR `missing_009` 与 `constraint_011` 在两种模式下均因 1GB/1.6GB 输入超过工具 3600s 时限（PROFILE_CRASH）。
- 投影导致未真正检验 6 条：GEIR `dtype_004/005/shape_007` 两模式，out 声明在描述符中丢失。
- 无拒绝义务的接受观察 17 条：ACLNN 6 条（format_003、constraint_016/020/022/023/024）、Kernel 5 条（format_003/006、dtype_005、dtype_004 的 VEC_ERROR、constraint_010 的 BIN 接受）、GEIR 6 条（dtype_001、format_003、format_006 各两模式）。
- 其余 4 条为通用图/编译失败：GEIR `missing_008` 的 E19999 是图结构错误、`constraint_010` 的 E40021 只是编译失败无具体原因，不能证明是 Shrink 的参数拒绝。

原记录中的 `matched=29` 把 GEIR 的通用图错误与无原因编译失败也计为匹配，本轮不沿用；`constraint_011` 的 FAIL 是文档契约问题而非测试误报。

## ST 评审与自验证

ST 自验证完成了 Kernel L0 39 行输入准备（返回码 0，精度列 SUPPRESSED，不是精度执行）与 Kernel/ACLNN 各 1 条真实 smoke（cross_check L1 PASS），报告与修复记录完整。保留的问题：SV-1（`float("inf")` 序列化）、SV-2（默认 XPU 端点 9096 断连，已改用 19196）、SV-3（安装预校验 undefined symbol，已 `--force` 安装）、SV-4（-0.0 标量缺失；本轮纠正其“无 +0.0”表述）。独立 ST 评审质量 `NEEDS_REVISION`，最终用例与评审快照不同且未复审，详见上文 P2。

## 源码与环境变化

- 复核运行期间，作者提交 `21b1221f`（10:39）修改 3 个文件：`aclnn_shrink.cpp` 的函数签名合并（clang-format）、`shrink_onnx_plugin.cpp` 的 CRLF→LF、`tests/ut/op_host/CMakeLists.txt` 的 OAT 头。Host 记录为 nonblocking source change。自定义包构建于 10:25–10:26（sha256 `0bf4325…`），早于该提交；三处均为格式/合规改动，不影响上板行为。
- 需要注意，`trusted-input-manifest.json` 的 `source_tree_digest` 与清单内这 3 个文件的字节不一致：清单内容对应运行后的 HEAD 21b1221f，而冻结提交为 55da2e3f。复核已改用 `git show 55da2e3f0` 读取冻结内容；读当前 `source/` 会得到已修复的实现。该差异属于审计绑定问题，不改变功能结论。
- 环境侧：默认 XPU 9096 端点 `/v1/run` 断连；私有包安装预校验失败后以 `--force` 完成；`a5-input-prepare` 因 `package-install.json` 缺失而 FAILED，执行输入由冻结用例集重新投影。另有 TTK 配置 receipt 记录的哈希与实际生效端点（19196）不一致，影响审计可追溯性；SAFE.05 要求的 Host 收据 `gm-datacopy-contract-audit.json` 未生成，静态结论依据源码与 CANN 头文件独立判定。

## 节点完成情况

板端 ACLNN、Kernel、GEIR、确定性、负例节点均完成真实 TTK 执行并保留原始 CSV/日志，`a5-exceptions` 的 57 条负例被重新对账。`a5-package-install` 与 `a5-input-prepare` 状态为 FAILED（环境/准备缺失，后续节点自行修复），`st-design-review` 为 SUCCESS 但质量 `NEEDS_REVISION`。Torch eager/graph 与 TensorFlow 通路因算子没有对应接口记为 OPERATOR_UNSUPPORTED，0 条执行，不产生数值结论；Large 用例与性能对比按执行策略未运行。静态 pre-commit 节点因 clang-format/OAT 失败，相关风格问题已在后置提交修复但未重跑验证。

## 覆盖缺口与未验证

未执行/未验证：ACLNN 72 条、Kernel 66 条、GEIR 8 条 Large；Torch eager、Torch graph（cst/dyn/aclgraph）与 TensorFlow 全部用例；GEIR L2 的 4 条超时负例；GEIR 同图/Session 复用；Kernel/GEIR 的确定性重复执行；GPU 参考与性能比值；ST 修复后最终用例的独立复审。上述缺口在 `coverage_status=PARTIAL` 与 `diagnostics` 中保留，未计为通过。

## 建议优先处理

1. 由产品/资料负责人裁定 self/out dtype 契约：补 `CheckDtypeValid` 相等校验，或同步修正 `aclnnShrink.md` 与 UT（当前文档与实现/UT 相反）。
2. 修正 Kernel 两处 GM 搬运为 `DataCopyPad+DataCopyExtParams`，并补 `InferShape` 失败日志。
3. 统一秩上限行为（tiling 显式校验，避免 BIN 路径接受秩 9），并在接口文档补齐秩/-1/-2/容量约束。
4. 修正 GEIR 投影与伴生 CSV，明确 out dtype/shape 负例在 GEIR 的适用性；为 cross_check 增加独立参考。
5. 对 ST 最终用例重跑独立评审并修正修复记录；补 NaN/-0.0/次正规/混合特殊值用例。
6. 后续报告中把“无误差指标”的 PASS 行单独统计，避免把执行成功表述为数值一致。


<!-- execution-counts:begin -->
## 执行与精度比较统计

以下按原始 CSV 和执行模式统计。提交记录数不等于独立用例数；原始 PASS 不代表完成有效精度比较；重试或不同模式的同名用例不自动合并，也不据此计算通过率。

| 节点 / CSV / 模式 | 提交 | 到达 | 未到达 | 执行未知 | 比较完成 | 比较通过 | 比较失败 | 比较缺口 | 空输出或无度量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a5-aclnn / runtime-evidence/a5/results/a5-aclnn/L0-batch/20261028-145321-ff4e38f4/L0.csv / precision | 25 | 25 | 0 | 0 | 22 | 22 | 0 | 0 | 3 |
| a5-aclnn / runtime-evidence/a5/results/a5-aclnn/L1-batch-1/20261028-145444-3385acaa/L1.csv / precision | 114 | 114 | 0 | 0 | 111 | 111 | 0 | 0 | 3 |
| a5-aclnn / runtime-evidence/a5/results/a5-aclnn/L1-batch-2/20261028-145838-3740de00/L1.csv / precision | 114 | 114 | 0 | 0 | 114 | 114 | 0 | 0 | 0 |
| a5-aclnn / runtime-evidence/a5/results/a5-aclnn/L1-batch-3/20261028-150326-35bffa1b/L1.csv / precision | 114 | 114 | 0 | 0 | 114 | 114 | 0 | 0 | 0 |
| a5-aclnn / runtime-evidence/a5/results/a5-aclnn/L1-batch-4/20261028-150754-2b692f5b/L1.csv / precision | 113 | 113 | 0 | 0 | 113 | 113 | 0 | 0 | 0 |
| a5-determinism / runtime-evidence/a5/results/a5-determinism/L0-batch/20261028-220151-ff2d087a/L0.csv / precision | 25 | 25 | 0 | 0 | 22 | 22 | 0 | 0 | 3 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/aclnn/L2-batch/20261028-154926-55b2c32a/L2.csv / precision | 24 | 24 | 0 | 0 | 7 | 6 | 1 | 17 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/kernel/L2-batch/20261028-155230-f51afd22/L2.csv / bin_precision | 11 | 11 | 0 | 0 | 0 | 0 | 0 | 11 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/kernel/L2-batch/20261028-155230-f51afd22/L2.csv / cst_precision | 11 | 11 | 0 | 0 | 0 | 0 | 0 | 11 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/kernel/L2-batch/20261028-155230-f51afd22/L2.csv / dyn_precision | 11 | 11 | 0 | 0 | 0 | 0 | 0 | 11 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/geir/source-const/L2-batch/20261028-155623-7457cd96/L2.csv / cst_precision | 8 | 6 | 2 | 0 | 0 | 0 | 0 | 6 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/geir/source-const/L2-continuation/20261028-165722-29869678/L2.csv / cst_precision | 3 | 2 | 1 | 0 | 0 | 0 | 0 | 2 | 0 |
| a5-exceptions / runtime-evidence/a5/results/a5-exceptions/geir/source-dynamic/L2-batch/20261028-191337-07bf08c2/L2.csv / dyn_precision | 11 | 8 | 3 | 0 | 0 | 0 | 0 | 8 | 0 |
| a5-geir / runtime-evidence/a5/results/a5-geir/source-const/L0-batch/20261028-130842-c0082050/L0.csv / cst_precision | 39 | 39 | 0 | 0 | 35 | 35 | 0 | 0 | 4 |
| a5-geir / runtime-evidence/a5/results/a5-geir/source-dynamic/L0-batch/20261028-133316-3749fd47/L0.csv / dyn_precision | 3 | 3 | 0 | 0 | 3 | 3 | 0 | 0 | 0 |
| a5-geir / runtime-evidence/a5/results/a5-geir/source-dynamic/L0-batch/20261028-133526-c071cd75/L0.csv / dyn_precision | 36 | 36 | 0 | 0 | 32 | 32 | 0 | 0 | 4 |
| a5-geir / runtime-evidence/a5/results/a5-geir/binary-const/L0-batch/20261028-135917-1f66d28e/L0.csv / cst_bin_precision | 39 | 39 | 0 | 0 | 35 | 35 | 0 | 0 | 4 |
| a5-geir / runtime-evidence/a5/results/a5-geir/binary-dynamic/L0-batch/20261028-142232-7cc92bb3/L0.csv / dyn_bin_precision | 39 | 39 | 0 | 0 | 35 | 35 | 0 | 0 | 4 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L0-batch/20261028-114445-33e562a6/L0.csv / bin_precision | 39 | 39 | 0 | 0 | 35 | 35 | 0 | 0 | 4 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L0-batch/20261028-114445-33e562a6/L0.csv / cst_precision | 39 | 39 | 0 | 0 | 35 | 35 | 0 | 0 | 4 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L0-batch/20261028-114445-33e562a6/L0.csv / dyn_precision | 39 | 39 | 0 | 0 | 35 | 35 | 0 | 0 | 4 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L1-batch-1/20261028-115409-c612a1cc/L1.csv / bin_precision | 114 | 114 | 0 | 0 | 114 | 114 | 0 | 0 | 0 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L1-batch-1/20261028-115409-c612a1cc/L1.csv / cst_precision | 114 | 114 | 0 | 0 | 114 | 114 | 0 | 0 | 0 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L1-batch-1/20261028-115409-c612a1cc/L1.csv / dyn_precision | 114 | 114 | 0 | 0 | 114 | 114 | 0 | 0 | 0 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L1-batch-2/20261028-121423-eb52b646/L1.csv / bin_precision | 114 | 114 | 0 | 0 | 110 | 110 | 0 | 0 | 4 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L1-batch-2/20261028-121423-eb52b646/L1.csv / cst_precision | 114 | 114 | 0 | 0 | 110 | 110 | 0 | 0 | 4 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L1-batch-2/20261028-121423-eb52b646/L1.csv / dyn_precision | 114 | 114 | 0 | 0 | 110 | 110 | 0 | 0 | 4 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L1-batch-3/20261028-123337-7bb03b2d/L1.csv / bin_precision | 114 | 114 | 0 | 0 | 114 | 114 | 0 | 0 | 0 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L1-batch-3/20261028-123337-7bb03b2d/L1.csv / cst_precision | 114 | 114 | 0 | 0 | 114 | 114 | 0 | 0 | 0 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L1-batch-3/20261028-123337-7bb03b2d/L1.csv / dyn_precision | 114 | 114 | 0 | 0 | 114 | 114 | 0 | 0 | 0 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L1-batch-4/20261028-125103-73c39a02/L1.csv / bin_precision | 114 | 114 | 0 | 0 | 114 | 114 | 0 | 0 | 0 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L1-batch-4/20261028-125103-73c39a02/L1.csv / cst_precision | 114 | 114 | 0 | 0 | 114 | 114 | 0 | 0 | 0 |
| a5-kernel / runtime-evidence/a5/results/a5-kernel/L1-batch-4/20261028-125103-73c39a02/L1.csv / dyn_precision | 114 | 114 | 0 | 0 | 114 | 114 | 0 | 0 | 0 |
| st-self-validation / runtime-evidence/st-design/attempts/kernel-L0-smoke/20261028-112941-cb2c541f/L0.csv / dyn_precision | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 0 | 0 |
| st-self-validation / runtime-evidence/st-design/attempts/aclnn-L0-smoke/20261028-113034-9c7153a7/L0.csv / precision | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 0 | 0 |

节点 a5-aclnn 执行状态：SUCCESS；精度与覆盖见上表，不能由节点成功推导用例通过。

节点 a5-determinism 执行状态：SUCCESS；精度与覆盖见上表，不能由节点成功推导用例通过。

节点 a5-exceptions 执行状态：SUCCESS；精度与覆盖见上表，不能由节点成功推导用例通过。

节点 a5-geir 执行状态：SUCCESS；精度与覆盖见上表，不能由节点成功推导用例通过。

节点 a5-kernel 执行状态：SUCCESS；精度与覆盖见上表，不能由节点成功推导用例通过。

节点 a5-tf-route 执行状态：OPERATOR_UNSUPPORTED；精度与覆盖见上表，不能由节点成功推导用例通过。

节点 a5-torch-graph 执行状态：OPERATOR_UNSUPPORTED；精度与覆盖见上表，不能由节点成功推导用例通过。

节点 a5-torch-route 执行状态：OPERATOR_UNSUPPORTED；精度与覆盖见上表，不能由节点成功推导用例通过。

节点 st-self-validation 执行状态：SUCCESS；精度与覆盖见上表，不能由节点成功推导用例通过。


<!-- execution-counts:end -->


<!-- performance:begin -->
## 性能专题

ratio = GPU 耗时 / NPU 耗时；越大越好。低于 1 时，NPU 耗时为 GPU 的 1/ratio 倍。统计仅覆盖有效配对用例，其余已测耗时仍保留，不作为功能通过或失败的门槛。

未执行：用户未启用性能节点。

<!-- performance:end -->
