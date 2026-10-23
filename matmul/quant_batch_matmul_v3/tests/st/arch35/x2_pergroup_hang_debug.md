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
