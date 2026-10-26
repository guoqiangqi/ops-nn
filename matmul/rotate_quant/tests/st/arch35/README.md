# RotateQuant arch35 回归用例

`ttk_kernel_rotate_quant_dav_920_series_st.csv` 和 `ttk_aclnn_rotate_quant_dav_920_series_st.csv`
分别提供 kernel 与 ACLNN 通路的 DAV_9201/DAV_9202 MX 回归用例，可同时用于 Ascend950 对照回归。
运行时选择对应芯片环境和 CSV，复用现有 RotateQuant golden 与比较器。

Kernel CSV 的第四个输入为可选 `group_list`，普通场景使用 `None` 占位，
`group_list_type` 使用默认值 0。ACLNN V1 的公开参数不变，无需该输入占位。

| 覆盖项 | 场景 |
| --- | --- |
| 平台 | DAV_9201、DAV_9202；Ascend950 对照 |
| 输入 dtype | FLOAT16、BFLOAT16 |
| 输出 dtype | FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2 |
| K | 32、64、128 |
| rotation | `[K,K]`、`[3,K,K]`，N=3K |
| M | 17 的尾块；32769 的多轮调度和尾块 |
| 量化属性 | axis=-1、roundMode=rint、scaleAlg=0、dstTypeMax=0、trans=false |

两份 CSV 的用例名称一一对应，检查 Y 与 scale。重点观察多轮任务能否正常结束，
以及最后一轮输出是否完整；Host UT 不能替代设备上的同步和精度检查。

Ascend950 的 K=256、分组功能继续使用原有 CSV；这些场景不属于 DAV_9201/DAV_9202 的支持范围。
DAV_9201/DAV_9202 的 HiFloat4 参数与形状由 Host UT 覆盖；当前 RotateQuant Python golden
仅实现 MX 量化，因此上述设备 CSV 不包含 HiFloat4。HiFloat4 的设备精度回归需要
匹配该平台的参考实现，不能直接使用 MX golden 判定。
