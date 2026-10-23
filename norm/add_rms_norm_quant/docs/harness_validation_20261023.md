# AddRmsNormQuant V1/V2 报告复现与处置记录

来源：检查平台联合报告 1184（2026-10-21）；另核对历史运行报告 924/927。
主线基线：e3f2542bf58fa87d615b9a0cb83737d10ff9381e。
TTK：e25508ae8ec321fd951b76127f02a5ec059f9078。
环境：Ascend950PR_9579，CANN 9.3.0 weekly.20261021.01，两套独立安装。
构建上限 -j8；全部 TTK --pc=1。旧报告未提供原输入二进制，本轮保留原 shape，
重新生成后冻结输入；不能宣称复用了历史随机字节。

## 已复现的根因与修复

- rank=0：V2 ACLNN 原放行，修复后返回 161002。SDK Shape.GetDim 对越界索引返回哨兵，因此报告附带的直接 host 越界读推断不成立。
- 输出契约：错误 xOut/resOut dtype、resOut shape 可被 tiling 放行并导致 GM 保护区越界；现在计算前拒绝。
- dst_type：4294967298 原按 int32 截断为 2；现在读取完整 int64 并校验合法枚举及输出类型。
- rstd：32B 仅容纳 8 float，实际 tiling 每核处理 19 行时原代码按行索引；NORMAL/SPLIT 改为顺序复用第 0 项。插桩未报错，不能描述为已捕获的硬件越界告警。
- legacy tiling：gamma rank>x rank 触发 size_t 减法下溢并卡死，TTK 910B compile-only + GDB 定位；修复后及时拒绝。zero_points2 缺 scales2 原被忽略，现拒绝；合法控制 key=3/block=16 不变。这不是 910B 上板结果。
- 大 epsilon：PERF Newton-Raphson 的中间倒数下溢，将非零结果变 0；大方差使用非 FTZ sqrt/div。
- 有限大数：平方/加法溢出与 norm*gamma 后再缩放的中间溢出均经冻结数据复现。前者按行缩放重算归约，后者仅对有限仿射参数的溢出 lane 重算；普通输入保持原计算数学。
- Golden：Torch FP64 基础算子参考避免与设备同错，FP16/BF16 在目标精度网格单次舍入；HIFLOAT8 的最终存储编码使用 en_dtypes。
- 文档与配置：补 dst_type、产品 dtype 组合和特殊值说明；32Bytes 改为 32 个元素；清理 CMake/JSON/头文件的格式和许可证；V2 补 950/350 构建配置。

## 有反证或仍需独立处理的报告项

- CODE.08：原报告复审已拒绝该 key 集合主张，保留其前置条件反证。
- ROUTE.04：普通 executor 在第二阶段成功/失败后均自动释放，增加二次销毁会 double free；进入第二阶段前的示例清理属于另一问题。
- ROUTE.09：当前 TorchAIR 默认 max-autotune GE 分支未注册报告指向的融合，Python IntType/FloatType 也不继承 NumberType，报告因果链不适用。真实 E2E 的 eager 通过，但自动 converter 查找未注册的 NpuAddRmsNormQuant，实际 IR 为 AddRmsNormQuant；这是另一个框架兼容性问题，未以本补丁宣称解决。
- 非 950 V2 ACLNN 对 zp2-only 的处理及参数组合错误码：仍待 Host UT 验证；不以当前 950 执行结果代替。
- 示例失败路径清理：源码存在可疑路径，故障注入验证尚未执行。
- V2 FP16 历史用例：小值域最大绝对误差 5.96046448e-08、超过 2^-16 的计数 0；另两例分别有 5/2 个 Inf 不一致。原 FAIL 保留，缺少实际三方芯片输出，尚未关闭。

## 验证结果

- 正式包：629 个内核编译任务编译完成，部署检查通过。
- 合法 kernel：V1 **352/352**、V2 **360/360**；与 Master 使用同一冻结输入及 golden。
- 定向 kernel：有限大数/特殊值 **62/62**、FP8/HIFLOAT8 大数输出 **9/9**、大 epsilon 等数值对照 **8/8**、rstd **7/7**、性能样本 **4/4**。上述 kernel 结果均为 BINARY_MATCH，精度和 GM 保护区检查通过。
- V1 原始 shape 历史 ACLNN：**2/2** 通过；V2 历史 FP16：**3 个原始 FAIL 保留**，未更改容差。
- 契约检查：kernel/ACLNN/GEIR **30 项**符合预期，包括非法输入拒绝及合法控制；这些禁用 golden 的控制项不计入数值通过数。legacy **3 项 compile-only**符合预期，未在 910B 硬件执行。
- 完整合法 V2 批次主要覆盖 output_res=False；output_res=True 由定向与历史用例覆盖。
- 两份接口文档通过适配仓库根工程布局的校验；静态同步扫描 5 个文件无 finding，其结果不能替代硬件验证。

性能为同一冻结输入、30 次 task-prof 的中位数；TTK warmup 使用空 helper。以下 4 个样本不代表全量性能结论：

| 用例 | Master / us | Revise / us | 变化 |
| --- | ---: | ---: | ---: |
| AddRmsNormQuantV2_kernel_0449_fp32_fp32_i8_s21_zp11_zp21_beta1_div0_shape1_16384 | 11.653 | 12.761 | +9.5% |
| AddRmsNormQuantV2_kernel_0416_fp32_fp32_i8_s20_zp10_zp20_beta1_div1_shape256_512 | 6.024 | 6.746 | +12.0% |
| AddRmsNormQuantV2_kernel_0352_bf16_fp32_i8_s21_zp11_zp21_beta1_div1_shape512_4096 | 33.543 | 34.738 | +3.6% |
| AddRmsNormQuantV2_kernel_0257_fp16_fp32_i8_s21_zp11_zp20_beta0_div0_shape1024_2048 | 28.292 | 28.788 | +1.8% |


完整原始报告、冻结数据哈希、逐项日志及失败结果存放在任务工作区
`reports/harness_validation_20261023/`。没有把未执行、SUPPRESSED、预期非法输入拒绝
或旧版本测试结果合并为当前代码的精度通过。

## 联合报告逐项处置索引

| 报告条目 | 状态 | 结论 |
| --- | --- | --- |
| DOC.02/1 | fixed | V1 README 缺 dst_type 已由源码/IR 对照复现并补充。 |
| DOC.03/1 | fixed | 按 OpDef 区分 310P、A2/A3 的 dtype 组合，并区分原生接口与 ACLNN 转换。 |
| DOC.04/1 | fixed | 两份 ACLNN 文档的 32Bytes 改为 32 个元素，与实现 numCol < 32 一致。 |
| DOC.07/1 | fixed | 补充按输出 dtype 区分的特殊值说明；950 INT8 的 Inf/NaN 见真实测试。纠正 V2 输入 Inf 必输出 Inf 的表述。 |
| CODE.04/1 | partial_claim_fixed | V2 ACLNN 的 rank=0 接纳已复现并补 min-rank；GetDim 越界读主张不成立，SDK 对越界索引返回哨兵。图模式标量不能与 ACLNN 契约混同。 |
| CODE.04/2 | tiling_fixed_api_pending | TTK 910B compile-only 复现 zp2-only 被忽略：tiling 数据与控制项相同。修复后 TTK compile-only 明确拒绝该组合；非 950 ACLNN 入口仍待 Host UT 验证，不声称已上板。 |
| CODE.05/1 | awaiting_reproduction | 非 950 V2 参数组合错误码待 Host UT 复现；未把源码判断冒充目标平台执行。 |
| CODE.18/1 | fixed | TTK 910B compile-only 在 gamma rank=3、x rank=2 时卡在 OnDynOpTiling；GDB 定位 vendor tiling 库循环，取证后仅终止该 worker。修复后同一用例迅速 OPTILING_FAILURE，控制项 key=3/block=16 不变；仅为 compile-only 验证，未在 910B 硬件执行。 |
| CODE.08/1 | rejected_by_report | 原报告复审已拒绝：公共 API 的 mode/scale 约束使所列 key 集合闭合。保留原审查反证，不重复修复。 |
| CODE.09/1 | fixed | 32B rstd 容量为 8 float，TTK 实际 tiling 每核 19 行；NORMAL/SPLIT 原按行索引。现逐行复用 rstd[0]。插桩 sanitizer 未报错，原/新输出均通过，不能声称抓到硬件 UB 越界告警。 |
| SCOPE.03/1 | fixed | V2 全局 compute_units 补齐 ascend950/ascend350，与 V1 支持配置一致。 |
| DEMO.04/1 | awaiting_reproduction | V2 示例失败路径缺清理的源码证据成立；补充故障注入示例验证的例外许可仍待回复，尚未执行或修改。 |
| DEMO.05/1 | fixed | 7 份 CMake 文件行尾空白已按字节扫描复现并清理。 |
| DEMO.05/2 | fixed | 9 份文件缺 EOF 换行已按字节扫描复现并补齐。 |
| DEMO.05/3 | fixed | V2 op_graph CMake 许可证改为仓库标准文本，保留 2026 年份。 |
| GOLDEN.05/1 | fixed | 主 golden 的参考数学改用 Torch 基础算子；NumPy 仅作数据桥接，HIFLOAT8 用 en_dtypes 做最终存储编码。 |
| GOLDEN.07/1 | fixed | 同一冻结输入 1e20，旧 golden 与设备均为 0，FP64 参考 resOut=1/y1=100。golden 改为 FP64，设备新增有限大数稳定归约及仿射中间溢出恢复；18 条先失败，最终 62 条定向验证通过。报告称 float16 可表示 1e19 是错误，实际涉及 FP32/BF16。 |
| SAFE.01/1 | duplicate_fixed | 与 CODE.09/1 同一 rstd 缓冲区根因，合并处理。 |
| SAFE.02/1 | duplicate_fixed | 与 CODE.09/1 同一 rstd 缓冲区根因，合并处理。 |
| ROUTE.04/1 | not_a_defect | 普通 executor 在第二阶段 CommonOpExecutorRun 成功/失败均自动释放；再手工释放会 double free。工作区申请失败尚未进入第二阶段的清理归 DEMO.04。 |
| ROUTE.09/1 | report_chain_not_applicable | 已装 TorchAIR 26.1 的默认 max-autotune GE 分支不注册该融合；Python IntType/FloatType 不继承 NumberType，报告的 isinstance 因果链不成立。缺手写 converter 这一事实不能单独证明所称默认融合失败。直接 E2E 已复现另一问题：eager 通过，TorchAIR 自动 converter 查找未注册的 NpuAddRmsNormQuant；实际 IR 名称为 AddRmsNormQuant。归档为框架转换器兼容性问题，未改写为默认融合缺陷。 |

来源：[检查报告平台](https://cann.cannbot.cn/harnessmcp-tests/evaluation/validation)。报告中的重复根因合并处理，未验证项保持打开。
