# X2 pergroup 挂起/异常消融测试

适用于当前 1952/5102 pergroup 低阶 API，A8W8/A8W4 共用。不影响 perchannel，
也不改变 Host tiling、分核、缓存预算或原有流水配置。
这些实验用于定位范围，不能代替设备日志，也不能将“关闭后不报错”直接当成根因证明。

## 配置入口

编辑 matmul/common/cmct/utils/qbmm_x2_pergroup_config.h 中现有的默认定义，
或通过实际生效的 kernel 编译参数传入 -D。不要在文件末尾重复定义宏。

    #define QBMM_X2_PERGROUP_DEBUG_STAGE 7
    #define QBMM_X2_PERGROUP_DEBUG_SYNC_MASK 0x3f

默认 7 / 0x3f 是完整执行。每次修改后重新编译并安装对应 kernel。
确认实际被加载的安装目录和编译产物已更新；必要时对比产物 hash。
不要仅凭“源文件已改”假设测试运行的是新二进制。

## 第一轮：逐级增加真实指令

先选一条稳定报错的 pergroup 用例，例如：

    x2pg_a8w4_perf_m35_k2048_n13056_g256_t0_pg

保持 DEBUG_SYNC_MASK=0x3f，不要同时改其它流水宏或单独覆盖 PROFILE 宏。
先测阶段 0，再按表递增；也可先测 4，随后在失败区间内二分。

| DEBUG_STAGE | 累计启用的真实操作 | 若上一阶段完成而本阶段异常，重点检查 |
| --- | --- | --- |
| 0 | 无；保留显式同步、循环、初始化和退出 | 同步骨架/入口/tiling/框架生命周期 |
| 1 | A、B 的 GM→L1 | A/B 地址、NZ 搬运参数、分段写入范围 |
| 2 | 再加 Scale GM→L1 和必要的尾部清零 | Scale 地址、行步长、窗口范围 |
| 3 | 再加 L1→L0A/L0B | LoadData 参数、L0 地址、转置路径 |
| 4 | 再加 MMAD | MMAD 参数、L0 输入、L0C 地址 |
| 5 | 再加 FixPipe | FixPipe 参数、量化 Scale、L0C→UB、相关同步 |
| 6 | 再加 Vector Cast/Add/bias/输出 Cast，以及 bias GM→UB | UB 范围、Vector 指令及数据依赖 |
| 7 | 再加 UB→GM 输出 | 输出地址、DataCopyPad 参数、MTE3 收尾 |

阶段 0～6 不写入有效结果，精度失败/输出不正确是预期现象。
判断标准是设备任务是否完成、是否仍报 AIC_ERROR/超时，而不是整条 TTK 是否 PASS。
阶段 0～6 不用于有效算子性能比较。只有阶段 7 且没有单独屏蔽时才恢复完整计算。

特别注意：MMAD/FixPipe 任一个关闭时，两侧的 unitFlag 自动置 0，
避免单缓冲路径等待一个已经被删除的隐式硬件握手。显式 M_FIX/FIX_M 不受影响。
因此阶段 4→5 在单缓冲场景同时恢复了 FixPipe 和它配套的 unitFlag。

## 阶段 3 完成、阶段 4 异常：限制每核 MMAD 次数

已报告的用例：x2pg_a8w4_perf_m35_k2048_n13056_g128_t1_pg。
该结果将范围缩到加入 MMAD 后的执行路径，但不能直接证明是 MMAD 指令参数错误：
L0 布局、地址、完成事件和计算加入后的时序仍需要检查。FixPipe/Vector 数据操作在阶段 4 未执行。

保持其它开关不变，先配置：

    #define QBMM_X2_PERGROUP_DEBUG_STAGE 4
    #define QBMM_X2_PERGROUP_DEBUG_SYNC_MASK 0x3f
    #define QBMM_X2_PERGROUP_DEBUG_MMAD_LIMIT 1

DEBUG_MMAD_LIMIT 为 0 时不限制（默认），正数 N 表示每个核最多执行前 N 条 MMAD，
计数跨 group、跨 N tile 连续，不是每组重新计数，也不是全设备合计。
超过次数只跳过 Mmad 包装函数内的真实指令，不跳过 LoadData、外层循环、buffer 相位、
M_MTE1、M_FIX/FIX_M、CV 信号或退出回收。阶段 4 的 unitFlag 保持 0。
配置限制只允许用于阶段 4：A/B 搬入和 MTE1/MMAD 必须开启，FixPipe/AIV 必须关闭。

建议先测 1，再测 2；都完成后测试 4、8、16、17，必要时在失败区间二分。

| 结果 | 下一步排查方向（不是根因证明） |
| --- | --- |
| 1 就失败 | 第一条 MMAD 的实际 M/N/K、dtype、L0A/B/C 地址，以及该条 MMAD 前后的依赖 |
| 1 完成、2 失败 | 第二条 MMAD 的输入/输出 ping-pong 地址与事件复用；还需排除时序问题 |
| 前几条完成、较大次数失败 | 根据实际 tiling 映射到 group、B 分段和 tile 边界，检查复用 |

对本用例 K/G=16；只有确认实际 baseK=128、每 group 恰好一条 MMAD 后，
LIMIT=16/17 才分别对应每核首个 tile 的全部 16 groups / 再进入下一 tile 的第一组。
末轮空闲核可能没有第 17 条指令。有限次数实验改变时序，不能将通过等同于布局/同步绝对正确。

若 LIMIT=1 仍失败，可保持 LIMIT=1，单独把 MTE2_SEGMENTED 改为 0 作对照，
再恢复它、单独把 GROUP_PAIR_PIPELINE 改为 0 作对照；不要同时更改多个开关。
这些对照使用现有保留完整同步的路径，不能通过删除 MTE1_M 或 M_FIX 等等待来绕过错误。

每次修改重新编译/安装。仅检查设备是否完成，不检查输出精度。
恢复完整算子必须将 DEBUG_MMAD_LIMIT 改回 0，再把 DEBUG_STAGE 改回 7。

## MMAD 数量阈值实验：增加 Scalar 完成确认

上述 G128/t1 用例已报告：分段开启时 LIMIT=8、9 完成，LIMIT=12、16 异常；
关闭分段后 LIMIT=16 仍异常，报错与之前的 AICORE_EXCEPTION 一致。
这不是“第 10 条 MMAD 已证实非法”，次数限制也会改变队列与流水时序；
也不能据此完全排除 B 路径，只能说关闭分段未解决。

下一轮保持已失败的配置，只改变新开关：

    #define QBMM_X2_PERGROUP_DEBUG_STAGE 4
    #define QBMM_X2_PERGROUP_DEBUG_SYNC_MASK 0x3f
    #define QBMM_X2_PERGROUP_DEBUG_MMAD_LIMIT 12
    #define QBMM_X2_PERGROUP_MTE2_SEGMENTED 1
    #define QBMM_X2_PERGROUP_DEBUG_MMAD_SCALAR_SYNC 1

SCALAR_SYNC 默认 0。为 1 时，Init 通过 TPipe 独立分配 M_S 事件；每条真实 MMAD
后立即 Set<M_S>、Wait<M_S>，让 Scalar 确认该条计算完成，再发后续指令。
原有 M_MTE1、M_FIX/FIX_M、CV 和所有初始化/收尾保持不变。
超过 LIMIT 跳过的 MMAD 不产生这对诊断事件。M_S 不预置初始信用，退出时直接释放，
因为每次 Set 已被紧随的 Wait 消耗，不能再添加一次无对应 Set 的退出 Wait。

- 若从失败变为完成：优先检查依赖、提前复用和队列时序；这仍不是某个事件错误的最终证明。
- 若仍失败：串行确认未解决，继续测 LIMIT=10、11，并结合设备异常 PC/错误寄存器与实际 tiling
  检查 MMAD 参数、L0 地址及其上游依赖。不能只靠测试是否完成来区分非法访问与死锁。

此开关只允许阶段 4 且 A/B、MTE1、MMAD 开启、FixPipe/AIV 关闭；配置头拒绝其它组合。
它仅用于故障诊断，不能用于性能对比。默认 0 时事件分配、成员和同步指令均不编译。
恢复完整算子时将 DEBUG_MMAD_SCALAR_SYNC 和 DEBUG_MMAD_LIMIT 都设为 0，再恢复 DEBUG_STAGE=7。
本地只有源码/协议检查，M_S 在所用 1952 CANN SDK 的编译和设备执行仍需实测。

## 逐条确认成功后：区分退出、L0A/B 与 L0C 等待

用户已确认 LIMIT=0（不限 MMAD 次数）且 DEBUG_MMAD_SCALAR_SYNC=1 时也能完成。
这支持时序/依赖问题，但尚未证明哪条原有事件错误，也未恢复 FixPipe/AIV 精度验证。

新增 DEBUG_MMAD_WAIT_MASK（默认 0），只增加独立 M_S 标记，不删除或消费原有信用。
不要与逐条确认同时开启：配置头会拒绝 SCALAR_SYNC=1 且 WAIT_MASK 非零的组合。

固定同一用例、输入、tiling 和其余流水开关，先恢复这个基线：

    #define QBMM_X2_PERGROUP_DEBUG_STAGE 4
    #define QBMM_X2_PERGROUP_DEBUG_SYNC_MASK 0x3f
    #define QBMM_X2_PERGROUP_DEBUG_MMAD_LIMIT 0
    #define QBMM_X2_PERGROUP_MTE2_SEGMENTED 1
    #define QBMM_X2_PERGROUP_DEBUG_MMAD_SCALAR_SYNC 0
    #define QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK 0

然后每次只改变 WAIT_MASK，依次测试 1、2、4（十进制与位掩码值相同）：

| WAIT_MASK | 新增的等待位置 | 定位目标 |
| --- | --- | --- |
| 0 | 无新增等待 | 复核原失败基线 |
| 1 / 0x01 | 每核所有 tile 提交后，仅一次 M_S Set/Wait；在 epilogue 释放事件、AIC 析构恢复 MMLayout 之前 | 退出时完成确认、收尾顺序 |
| 2 / 0x02 | 每次真实 MMAD 后记录其 L0A/B 槽位的完成标记；同槽位下一次 LoadData **发出之前**才等待 | M_MTE1 对 L0A/B 复用的保护及相关时序 |
| 4 / 0x04 | 每 group 的全部 MMAD 提交后记录该 L0C 槽位的完成标记；同槽位下一 group 的首条 MMAD **发出之前**才等待 | L0C 的 M→FIX→M 信用链及 group 复用时序 |

两个槽位探针都不是“复用前临时发一个 Set、等待全部已提交 MMAD”：
生产时记录的是该槽位的旧 MMAD 标记，因此可以保留另一槽位的计算重叠。
L0C 探针的等待位于调用者已提交 LoadData/MTE1_M 之后，避免像 L0A/B 探针一样提前拦住输入搬运。
cmatrixInitVal 标识 group 的首条 MMAD；一组有多条 K chunk 时不会每条都等 L0C 标记。

生命周期说明：

- 每个探针使用 TPipe 分配的独立 M_S ID，不借用/消费 M_MTE1、M_FIX 或 FIX_M 的 ID。
- 槽位首次使用不等无来源信号；只有 pending=true 时才 Wait，随后清零 pending。
- 为避免遗留标记，两个槽位探针退出时也要等待最终 pending 标记并 Release。
  所以必须先看 WAIT_MASK=1 的结果；不能把两个槽位探针的退出等待收益误认为循环内收益。
- L0A/B 只为实际执行的 MMAD 发标记；L0C 每组发一次，LIMIT 屏蔽组也保持收发配对。
- 组合掩码按位 OR；最大 7 最多占用 5 个 M_S ID。建议先测单项，必要时再测 6（L0A/B+L0C）。

结果解读（均为下一步方向，不是根因证明）：

| 结果 | 下一步 |
| --- | --- |
| 1 成功 | 优先检查退出 drain、事件释放和 MMLayout 恢复顺序；不需要先保留循环内串行等待 |
| 1 失败，2 成功，4 失败 | 优先查 L0A/B 完成事件、同槽位 LoadData 与 MMAD 读的先后关系 |
| 1 失败，4 成功，2 失败 | 优先查 L0C 信用链、同槽位 group 切换和控制时序 |
| 2、4 都成功 | 两个等待可能掩盖同一个时序问题；G128/baseK128 时两类槽位相位高度相关，不能强行二选一 |
| 1、2、4 都失败 | 再测 6；若仍失败而逐条确认成功，需继续检查更早的预取/控制发射等依赖，并结合设备日志 |

这些探针仍仅允许阶段 4，不能用于有效算子性能或精度比较。
恢复完整算子时 WAIT_MASK、SCALAR_SYNC、LIMIT 都设为 0，再将 DEBUG_STAGE 改回 7。
源码与抽象事件模型检查不能替代 1952 SDK 编译、实际指令时序和设备验证。

## 槽位等待均失败后：区分 B 预取与下一组 LoadData 提交

用户已报告 WAIT_MASK=1、2、4、6 均失败；逐条 SCALAR_SYNC=1、LIMIT=0 可以完成。
这还不能证明某条原有同步缺失。新探针改为在提交点新发 M_S Set/Wait，
等待此前已提交的全部 M 管线工作（包括另一槽位），而不是等待旧槽位标记。

固定配置：

    #define QBMM_X2_PERGROUP_DEBUG_STAGE 4
    #define QBMM_X2_PERGROUP_DEBUG_SYNC_MASK 0x3f
    #define QBMM_X2_PERGROUP_DEBUG_MMAD_LIMIT 0
    #define QBMM_X2_PERGROUP_MTE2_SEGMENTED 1
    #define QBMM_X2_PERGROUP_MTE2_BASEK_COUNT 4
    #define QBMM_X2_PERGROUP_DEBUG_MMAD_SCALAR_SYNC 0
    #define QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK 0
    #define QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_B_PREFETCH 0
    #define QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_GROUP_LOAD 0

最后两个开关默认 0，按下表分别测试，每次重新编译安装并使用同一条失败用例：

| B_PREFETCH | GROUP_LOAD | 实际等待位置 |
| --- | --- | --- |
| 0 | 0 | 失败基线，无新增等待 |
| 1 | 0 | WaitBInL1Ready 内，下一段 CopyBInL1Segment 调用前；不改当前 tile 首段 B 的提交 |
| 0 | 1 | 每个 group 首次 LoadData A/B 前；在该轮 B 预取之后。常规多 L1 窗口路径也仅等第一窗首块 |
| 1 | 1 | 两个位置都等待；仅在单项结果后测试组合 |

B_PREFETCH 只在 enableSegmentedB_ 为真且确有下一段时触发：非 B 全载模式，
多 group L1 窗口覆盖完整 K，K 大于分段 K，baseK 满足权重 C0 对齐且整除 groupSizeK。
MTE2_SEGMENTED=0 时配置头拒绝此探针；运行时未进入分段路径则探针不触发，
不能把这种测试当作“加等待仍失败”。保持之前 G128/t1 的完整 K 分段配置。
按 K2048、baseK128、4 个 baseK 一段计算，每 tile 有 4 段、3 次下一段预取等待；
G128 每 tile 有 16 次 group 首块等待。首组尚无 MMAD 时也可以安全 Set/Wait。

两个开关共用一个独立 AllocEventID<M_S>，每次 Set 紧随 Wait，不预置信号、不留 pending，
退出仅 Release；不额外加入退出等待。关闭时成员、分配和诊断指令均不编译。
禁止与旧 SCALAR_SYNC/WAIT_MASK 同开，且仍只允许完整输入的 Stage 4。

- 仅 B_PREFETCH 成功：优先调查下一段 B 提交附近的时序，不等于 B DMA 参数已证实错误。
- 仅 GROUP_LOAD 成功：优先调查下一组输入提交与前一组 M 完成的先后关系；
  它等待所有已提交 M 工作，比 WAIT_MASK=2 的同槽位旧标记更强。
- 两个都失败：不能排除等待点前已发出的控制、Scale、首段 B 或其他工作；
  下一步继续移动等待点并结合设备 PC/异常寄存器，不应直接永久串行化全部 MMAD。

这是故障定位，不是性能优化或精度验证。恢复完整算子时将两个新宏及旧诊断宏全部清零，
再恢复 DEBUG_STAGE=7。

## L0 地址修正验证与完整计算恢复

用户实测：B_PREFETCH=1/GROUP_LOAD=0 失败，B_PREFETCH=0/GROUP_LOAD=1 成功。
本地 10 月 12 日保存的 1952/CANN9.2 设备预处理产物中 ASC_L0A/B_SIZE 为 0，
TOTAL_L0A/B_SIZE 均为 64 KiB。这是地址别名的线索，不是本次失败构建的直接证明。

本轮仅在 pergroup 中恢复旧版 L0A/B 容量来源：

- A 半区元素数：TOTAL_L0A_SIZE / 2 / sizeof(AType)。
- B 半区元素数：TOTAL_L0B_SIZE / 2 * ELEMENTS_PER_BYTE，INT4 为每字节两个逻辑元素。
- LoadData 和 MMAD 共用 GetA2/GetB2，通过同一 bufferId 选择槽位。
- Tensor 长度同样使用各自的 TOTAL 容量；不修改公共 arch.h、L0C、tiling 或原有事件。

地址修正的首次验证配置为：Stage=4，LIMIT=0，SYNC_MASK=0x3f，MTE2_SEGMENTED=1，
MTE2_BASEK_COUNT=4；SCALAR_SYNC、WAIT_MASK、B_PREFETCH、GROUP_LOAD 全部为 0。
额外 M_S 的成员、分配及等待不编译；A/B/Scale、MTE1、MMAD 全开，FixPipe/AIV payload 关闭。
重新编译安装后先跑原失败 G128/t1 用例，只检查正常完成，不验证输出精度。
用户已确认此 Stage 4 配置成功。当前默认已恢复 DEBUG_STAGE=7，完整启用
FixPipe、AIV 计算/搬运和输出；其余配置不变，所有额外 M_S 探针仍关闭。
重新编译安装后验证完整算子的精度和多 shape 稳定性；Stage 4 成功不等于精度通过。
源码与地址/协议模型回归不能替代目标 SDK 编译和设备验证。

## 第二轮：阶段 0 也异常时，分离同步组

固定 DEBUG_STAGE=0，确保没有单独开启任何 PROFILE 阶段。
DEBUG_SYNC_MASK 的每一位控制整组初始 Set、运行 Set/Wait、退出 Wait：

| 位值 | 对应事件 |
| --- | --- |
| 0x01 | L1/分段：MTE1↔MTE2 |
| 0x02 | L0A/B：M↔MTE1 |
| 0x04 | L0C：M↔FIX |
| 0x08 | Scale：MTE2↔FIX |
| 0x10 | CV ring：FIX↔V；relay 模式则对应 FIX↔MTE2 |
| 0x20 | AIV 内部：MTE2↔V、V↔MTE3、MTE3→MTE2 |
| 0x3f | 全部显式事件 |
| 0x00 | 不发这些显式事件；仍保留 Alloc/Release、barrier、框架和调度代码 |

建议顺序：

1. 0x00：若仍失败，不应继续归因于这些显式 Set/Wait；检查入口/tiling/框架初始化退出，并获取设备日志。
2. 分别测 0x01 / 0x02 / 0x04 / 0x08 / 0x10 / 0x20，找出单组失败项。
3. 若各组单独通过，而 0x3f 失败，再测 0x3e / 0x3d / 0x3b / 0x37 / 0x2f / 0x1f，
   分别去掉 L1 / L0 / L0C / Scale / CV / AIV 内部同步，检查组间依赖。
4. 记录配置、是否完成、首个错误码和对应设备日志；不要只记录耗时。

禁止在真实计算或搬运启用时去掉同步组，配置头会以 #error 拒绝这种组合。
恢复阶段 1～7 前，务必将掩码改回 0x3f。

## 第三轮：定位到具体流水后单独屏蔽

支持以下覆盖，未显式覆盖的阶段继承总开关和 DEBUG_STAGE：

    QBMM_X2_PERGROUP_PROFILE_AIC_WORK
    QBMM_X2_PERGROUP_PROFILE_AIC_MTE2
    QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A
    QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B
    QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE
    QBMM_X2_PERGROUP_PROFILE_AIC_MTE1
    QBMM_X2_PERGROUP_PROFILE_AIC_MMAD
    QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE
    QBMM_X2_PERGROUP_PROFILE_AIV_WORK
    QBMM_X2_PERGROUP_PROFILE_AIV_COMPUTE
    QBMM_X2_PERGROUP_PROFILE_AIV_MTE2
    QBMM_X2_PERGROUP_PROFILE_AIV_MTE3

AIV_COMPUTE 包括所有 Cast/Add、融合 VF 和 bias 加法；AIV_MTE2 是 bias 搬入；
AIV_MTE3 是输出搬出。例如阶段 1 失败，可以固定阶段 1，分别将 MTE2_A、MTE2_B
置 0，检查仅 B/仅 A 搬运。

不要让消费者读取已关闭生产者留下的未初始化数据来判断根因。
尤其不要在关闭 Scale 搬运后单独开启带量化的 FixPipe。
阶段屏蔽改变了时序；“关闭某项后通过”也可能是掩盖竞争，不一定是该指令参数错误。

设备异常后先结束失败进程，并确认设备恢复可用再跑下一配置。
本地回归测试只能检查宏覆盖、事件调用保持和抽象模型，不替代 CANN 编译与设备验证。
