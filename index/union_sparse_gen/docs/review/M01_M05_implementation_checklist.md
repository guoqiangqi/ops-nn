# M01～M05逐项实施清单与证据

> 本页记录7057d588d的M01～M05历史验收；M06现已接续实施，当前范围/名称以[M06报告](../m06_validation.md)为准。


对照输入：侧线程《UnionSparseGen 六项整改执行清单》（2026-11-11）。基线dbb58307b。下列每项独立验收；不以“同一文件已经改过”代替行为验证。

**范围约定：本轮先做M01～M05，M06暂缓。** 新清单M04/M05中引用的默认Y128、G字段新名称、只交付有序mode0，均依赖M06；此次不得先写成实际接口。当前保留Y4/8/16/128、W8/16/32、既有排序/补尾能力、blockY默认8及numQUnionGroups名称。M03必须的mask_type字段迁移不等于重筛ATK的200项规格。

## M01：max属性数值完全忽略

**意图。** 实际长度只来自cu/seqUsed。max小于实际长度、为0或为-2都不能影响一个合法调用，也不能改变地址、G/Lmax/U、causal或key。仍要求参数满足INT64 ABI，缺实际长度仍报错。

**本项文件清单。**

- [x] `torch_extension/union_sparse_gen.py`：公共包装删除正数上界比较、公共/Fake删除max>=-1限制；不读取NPU长度。
- [x] `op_api/aclnn_union_sparse_gen.cpp`：valid/names/values/expected四组校验条目一起删除max限制，保留其他属性错误定位。
- [x] `op_host/union_sparse_gen_contract.h`：Attributes只校验实际需要的layout；全部调用点同步。
- [x] `op_host/union_sparse_gen_infershape.cpp`：不再读取/限制max数值，仍按显式G/Lmax推导。
- [x] `op_host/arch22/union_sparse_gen_tiling.cpp`、`arch35/union_sparse_gen_tiling.cpp`：去掉max限制及旧错误文字。
- [x] `tests/golden.py`：两个集合参考删除max数值限制，保留真实长度、容量和字节约束。
- [x] CPU/Meta/DFX测试：旧max=-2负例迁移；DFX用后续非法layout证明max没有提前阻断。
- [x] ACLNN/Torch/Excel/接入说明：统一写“忽略”，不再写上界或max-only回退。

**本项不做。** 不改合并算法、writer、UB、key；不新增同步，不取消真实长度校验，不做max-only入口。

**本项验收。** CPU、两端设备均用-2/-1/0/1/999999检查三个完整输出；两端Fake接受被忽略值。错误码专项和性能结果见[验证报告](../interface_contract_m01_m05_validation.md)。

## M02：条件可选cuQ及固定请求槽位

**意图。** cu决定存储位置，seqUsed决定有效长度。没有cuQ表示调用方承诺等容量槽位，不表示可以丢弃packed TND边界。

| 模式 | batch/存储位置 | 有效长度/必传条件 |
|---|---|---|
| 前缀 | B=cuQ.shape[0]-1，qBase=cuQ[b] | Q优先seqUsedQ，否则cu差分；KV至少有cuKV或seqUsedKV |
| 无cuQ固定槽位 | B=seqUsedQ.shape[0]，Sq=T/B，qBase=b*Sq | 两侧seqUsed必传；Q在[0,Sq]内，KV不受Sq限制；B=0须T=G=0 |

固定模式兼容cuKV时只验证描述符，不读取其内容，推荐传空。G仍按有效Q逐请求求和，不是T/W。Union没有下游layout信息，不伪造对所有PA/TND误用的识别能力。

**本项文件清单。**

- [x] `op_host/union_sparse_gen_def.cpp`、`op_graph/union_sparse_gen_proto.h`：输入槽位2改OPTIONAL/OPTIONAL_INPUT，dtype与顺序不变。
- [x] `torch_extension/union_sparse_gen.py`：公共、schema、launch、Fake支持None；B/Sq来自描述符，公共CPU入口校验真实有效长度。
- [x] `torch_extension/csrc/union_sparse_gen.cpp`：cuQ改optional Tensor，所有Tensor方法先检查has_value。
- [x] `op_api/aclnn_union_sparse_gen.h/.cpp`：条件校验长度组合、T%B与B=0；对空cuQ及固定模式兼容cuKV跳过Contiguous。
- [x] `op_api/union_sparse_gen_l0.h/.cpp`：核对原指针/OP_INPUT位置能透传None，未生成完整合成cuQ；无需为可选性改变形参顺序。
- [x] `op_host/union_sparse_gen_contract.h`：共享BatchSize只处理描述符；不回读长度内容。
- [x] InferShape及A2/A5 tiling：所有B来源改为按模式解析，统一条件长度和batch检查。
- [x] `op_kernel/arch22/union_sparse_gen_simd.h`：Init记录cuQ指针是否存在，LoadMeta无cuQ不DMA，Locate按请求号×Sq定位；固定模式不读cuKV。
- [x] `op_kernel/arch35/union_sparse_gen_simt.h`、`union_sparse_gen_extended.h`：有序与共用membership定位都支持固定槽位。
- [x] 两套tiling data头已核对：现有totalQ/batch与空cuQ指针足够表达Sq/模式，未增加字段或key；普通包与插桩包均重编译。
- [x] 两个CPU参考、手工输出、Meta/DFX及设备检查覆盖None、padding、空请求/空batch及等价前缀。

**本项不做。** 不用cumsum(seqUsedQ)定位，不用max作存储步长，不新增Q/KV layout属性或Device→Host回读。

**本项验收。** 手工H1/B2/T32/K2、usedQ=[3,9]、usedKV=[257,1024]得到G3/L8/U8及三个完整预期输出；两端24项设备检查含各key的固定/前缀等价、B0和独立有效长度；每项50次确定性已通过。内存/同步证据见验证报告。

## M03：bool改为整数maskType枚举

**意图。** 为后续mask模式留接口空间，本轮计算能力仍仅causal。仅接受1；不能把2等非零值先转bool放行。

**本项文件清单。**

- [x] OpDef/图原型：`mask_type: Int=1`，保持属性序号3。
- [x] ACLNN、L0和C++ launcher：`int64_t maskType`，OP_ATTR/ACLNN_CMD均透传整数，不保留bool中转。
- [x] Python公共/launch/Fake/schema：统一`mask_type: int=1`，删除正式旧关键字与别名。
- [x] Host contract定义kMaskType及MaskType::Causal；两端tiling按int64_t读取，图入口同样校验支持值。
- [x] 两个CPU参考、DFX Arguments与负例：0/-1/2/3拒绝，默认1与显式1等价。
- [x] 样例、ATK generator/YAML/executor及JSON配置：新整数字段；原200项几何/seed/属性组合不重筛。
- [x] ACLNN/Torch文档及Excel：类型/名字/默认值/支持值相互一致，说明调用方须重编译。

**本项不做。** 不实现maskType0，不改变右下对齐，不新增mask key或永远为1的Device动态分支；下游消费exactMask的mask_mode=3不变。

**本项验收。** 两端编译/设备已通过新整数ABI；Fake及DFX拒绝非1；旧命名拒绝检查单列。源码搜索只允许明确迁移历史/负例保留旧词。

## M04：三份正式评审交付件同步

**意图。** 文档、Excel和实际实现必须一致，不能把第六项的未来接口提前写成已支持。

**本项交付清单。**

- [x] [ACLNN文档](../aclnnUnionSparseGen.md)：保留原模板章节、参数表及产品表；更新cuQ条件、max忽略、maskType与错误码。
- [x] [Torch评审](../torchapi_union_sparse_gen.md)：保留背景/价值/实现方案结构，区分CPU包装与NPU低层G/Lmax，添加固定槽位示例及ABI迁移说明。
- [x] [评审Excel](UnionSparseGen_算子接口评审表.xlsx)：复制原基稿，保留原11列表头、顺序、合并范围、行高、列宽和styles.xml。仅B2/E4/I4/F14/G14/H14/I14/H18/H19修改；I14从bool变整数1是本项要求。
- [x] README、设计和模型接入/构建文档按新实际接口统一；不新增A3实机结论。
- [x] 三份交付件及验证报告纳入本轮PR源分支提交；README与验证报告提供相互入口，PR描述提供固定提交链接。

**本项不做。** 不改变标准ACLNN模板；不将内部实现附录并入正式API说明。不在M06暂缓时把默认值写128或把G字段改新名。

**本项验收。** Excel已渲染对比，原结构和非目标内容不变；最终参数顺序/类型/可选性与头文件、OpDef、schema交叉检查。

## M05：独立ACLNN内部实现说明

**意图。** 让评审者明确HostAPI如何执行，不把外部小算子基线画成融合算子的内部计算图。

**本项内容清单。**

- [x] [内部说明](aclnnUnionSparseGen_implementation_internal.md)独立于对外ACLNN文档；按用户模板标识内部评审用途及发布前清理要求。
- [x] 三张计算图：前缀、固定槽位、校验后G=0空执行计划。
- [x] 归属ops-nn/index；没有原生aten对应项，列真实自定义schema和ACLNN签名。
- [x] 参数表保留用户指定列，不虚构CPU/GPU生产后端；CPU标杆仅作测试。
- [x] Host约束、字节/溢出/partial/padding、异常、兼容性六部分按实际实现核对。
- [x] IR来自实际图原型：可选cuQ、Int mask_type、现有G字段及默认Y8；M06的名称/范围依赖明确待后续同步。
- [x] 内部说明作为独立文件纳入本轮PR源分支提交；普通包/插桩包及实测状态见验证报告，PR描述提供独立评审链接。

**本项不做。** 不虚构Sort/Cast/AICPU兜底，不假定Host已读取所有Device值，不把草稿当设备通过证据。

## M06：未实施

规格收口、默认Y128、G更名totalqUnionNum、重新定义200项本期ATK均暂缓；这些依赖项不作为M01～M05完成状态的一部分。未来实施M06时再同步正式文档、Excel和内部IR，避免出现文档/实现错位。
