# RotateDualLevelQuant NN/Tensor 内部接口约定

本约定对应 Ascend950 上的双级 Tensor pipeline。NN Host、TilingData、外层 kernel、kernel UT 与实际选中的 Tensor 源码必须配套；接口接通不等于 Ascend950 设备编译、精度和性能验收已经完成。

## 平台与组件

- 仅支持 Ascend950，使用原始行 Split-M，AIC:AIV 为 1:2。
- 矩阵乘复用公共 `block_mmad_matmul_fixpipe_opti.h`，policy 保持四个模板参数。
- 普通/分组任务复用公共 basic/grouped scheduler，由 `RotateDualLevelQuantKernel` 调度完整的 512 宽块。
- 后处理使用 `BlockEpilogueRotateQuant<BF16,Y,Scale,Fusion,true>`，同一对象负责收集、level0 归一化及 MX 量化。level0 不再使用独立头文件。
- 构建必须选择包含配套双级 kernel 和统一 epilogue 接口的 Tensor 提交，通过实际 C++ 模板接口检查兼容性。

## 构建与参数

生产构建与 kernel UT 直接包含并实例化配套的 Tensor 模板，通过实际类型、成员接口和工作区容量检查兼容性。构建不再注入 NN pipeline 版本宏，也不按 Tensor 头文件的版本数字拦截编译。

Host 与 Device 共用 `RotateDualLevelQuantTilingData` 定义，Host 按 `sizeof(data_)` 序列化，入口按同一结构体读取。TilingData 不携带独立版本字段，入口保留空输入判断；修改结构体后必须配套重编译 Host、kernel 和 UT，旧包及旧 tiling 数据不能与新布局混用。

Ascend950 设备编译通过现有 `add_ops_compile_options(RotateDualLevelQuant ...)` 接口传递 `--cce-auto-sync=off`、`--cce-no-dcache-flush` 和 `-DENABLE_CV_COMM_VIA_SSBUF=true`。这些选项只作用于该算子，在首次生成 Python wrapper 时写入；手动同步由算子和 Tensor pipeline 负责。CPU kernel UT 保留 dtype 和 SSBUF 宏，不传设备编译器选项。

内层模板为：

```cpp
RotateDualLevelQuantKernel<ProblemShape, BlockMmad, BlockEpilogue, EnableGrouped>
```

参数由 `problemShape`、`mmadParams`、`groupParams` 和 `epilogueParams` 组成。
`epilogueParams.level0` 保存 level0 的输出、容量及偏移，`epilogueParams.mx` 保存 y、level1 scale 和 MX 属性。
没有 `epiloguePipeline` 成员。

NN 向公共 Block 传递 `mmadParams.ubDB=tiling.ubDB`、`ubPitchGran=tiling.ubPitchGran` 和 `splitM=1`。
公共 Block 负责输入 slot 的生产端同步，双级内层负责接收和释放。外层不另行维护槽位序号或预发 ACK。

## 数学顺序

1. FP16/BF16 输入与同类型 rotation 做 FP32 Cube 累加，Fixpipe 转为 BF16。
2. 可选 alpha 生效时按现有每 32 元素截断规则处理。
3. 每个原始行的 512 元素块计算 FP32 level0 scale，并以 FP32 除法、RINT BF16 转换原地归一化。
4. 对归一化结果做每 32 元素的 MX 量化，关闭重复截断，输出 y 与 level1 scale。

level0 分母由 y 类型决定：FP4 E2M1 为 6，FP8 E4M3FN 为 448，FP8 E5M2 为 57344。
`dst_type_max` 保持现有 level1 用途。尾块补零计算，仅写有效数据；level1 奇数尺度后的 padding 编码为 0。
分组未覆盖的行保持输出初值。输入输出及属性的公开约束见 ACLNN 文档。

## 任务、行块与寻址

令 H=mL1，r=ceil(H/2)，Q=ceil(N/512)。Host 继续枚举 H=16/32/48/64，r 不超过 32。
普通任务数为 ceil(M/H)*Q；分组任务数由 Device group_list 的实际行数决定，Host 不读取其值。
同一 512 宽任务内，各个 K 切片使用同一原始行划分。AIV0 处理前半行，AIV1 处理后半行，零行 AIV 仍参与输入握手。
共享/按列块旋转和两种 group_list_type 的寻址保持原有定义。

## UB 布局与 tiling

U 为平台可用 UB 容量，必须与 Device `TOTAL_UB_SIZE` 的槽位边界保持一致。
P=AlignUp(K,ubPitchGran)，`ubPitchGran=16` 的单位为 BF16 元素，对应 32 字节对齐。

```text
I = Align32(r*P*2 + 512)
W = Align32(55296 + r*512*2 + 512 + r*32)
privateBase = I

slot0Base = 0
slot1Base = U/2             // 仅 ubDB=2 时使用

单缓冲容量：I+W <= U
双缓冲容量：I+W <= U/2
```

I 包含 Fixpipe 接收数据与读取保护空间。W 是唯一的一套私有量化工作区，包括 MX 输入及输出暂存、collect/guard、FP32 level0 scale 暂存。
接收 slot 按 K 宽结果轮转，W 不随 slot 切换，也不重复分配。

| TilingData 字段 | 语义 |
|---|---|
| ubDB | Fixpipe 接收槽数，1 或 2 |
| ubPitchGran | 接收行跨度对齐粒度，单位为元素 |
| fixpipeReceiveBytes | I，同时是私有工作区的基址 |
| quantWorkspaceBytes | W，包含完整私有量化空间 |
| mxWorkspaceBytes | 55296 字节，位于 privateBase 起点 |
| collectUbOffset | 相对 privateBase，为 mxWorkspaceBytes |
| collectUbBytes | r*512*2+512 |
| level0ScaleUbOffset | 相对 privateBase，为 collectUbOffset+collectUbBytes |
| level0ScaleUbBytes | r*32 |
| totalUbBytes | 单缓冲为 I+W，双缓冲为 max(I+W,U/2+I) |

Host 先按单缓冲完整容量和原有 L1/L0 约束选定 H，再判断是否可以启用双缓冲，不为开启 UBDB 强制缩小行块。
普通模式中，N>K 或任务数大于使用核数时，至少部分核可能处理多次 Fixpipe 输出；分组模式保守地视为可能多次输出。
满足这一条件且 I+W<=U/2 时选择 ubDB=2，否则选择 1。
即使只有一个完整 512 宽任务，K=32 时也存在 16 次输出，能够使用双接收槽。

例如 U=253952、H=64、K=P=256 时，I=16896、W=89600，私有区终点为 106496，双缓冲最高地址为 143872。
这与 2W=179200 不同。旧的 ubStageCount、ubWorkspaceStrideBytes 和整套工作区轮转语义不再使用。

## 同步及工作区生命周期

1. 两个 AIV 分别为每个实际接收 slot 预发 ACK，包括零行和空闲核。
2. 公共 Block 等待该 slot 的 ACK，Fixpipe 写入对应 UB，发送 READY。
3. 两个 AIV 等待 READY；有行的 AIV 将当前 K 切片复制到私有 collect，随后各自立即归还 ACK。
4. 收集完整逻辑块后，执行 Gather、level0、MX。不能等到收集全部切片后才归还输入 slot，否则可能挂死。
5. 使用本地 event 2 建立 V→MTE3 依赖，依次写回 level0 scale、y 和 level1 scale，再等待 MTE3→V，随后才能复用私有工作区。
6. AIC 回收每个 slot 最后的 ACK；AIV 恢复 saturation strategy。

槽位序号按每次 K 输出推进，跨任务和 group 连续。输入事件 0/1 与输出事件 2 分离。
epilogue 的双级模式不额外获取或释放 Fixpipe 输入 credit。
GM 中不增加中间结果缓冲；空输入的 workspace 为零，非空输入保留框架系统 workspace。

## 验证要求

- 生产构建和 kernel UT 均只选择 Ascend950，检查实际 Tensor 模板接口及 Host/Device 的共享 TilingData 布局。
- Host UT 覆盖接收空间、私有空间、单/双缓冲精确边界和容量不足时的行块选择。
- 联合接口编译覆盖 FP16/BF16 × FP4/E4M3FN/E5M2 × normal/grouped。
- 调度覆盖单行、零行 AIV、K=32/64/128/256、尾部不足 512、空 group、分组后缀保留以及跨 group 槽位连续性。
- 最终仍需 CANN 真实设备编译、Ascend950 精度及性能验证。SDK 桩编译和调度模拟只能证明各自覆盖的接口与调度约束。
