## 2. 架构设计

### 2.1 逻辑视图

本算子技术路线承接 DESIGN_PREP 路线决策：**复用 atvoss `ReduceSch` 归约模板框架**（同仓 `norm/lp_norm_v2` 已在 950（arch35/DAV_3510）落地验证的同款框架，用户已批准）。该框架的 kernel 侧实现本身经 MicroAPI/Reg 指令层生成，即"框架上层模板 + 底层 RegBase 代码生成"，与 DAV_3510 vector 类算子的默认能力路线一致，无需另起手写 RegBase 单算子 kernel（该路线仅作备选说明，不采用）。

各层职责与核心文件如下（输入 `x`、输出 `y` 的数量与名称与 spec.yaml 一致：单输入单输出）：

| 层次 | 职责 | 核心文件 |
| --- | --- | --- |
| `op_host` | OpDef 注册与 Host 侧推导、tiling | `op_host/lp_norm_reduce_def.cpp`、`op_host/lp_norm_reduce_infershape.cpp`、`op_host/arch35/lp_norm_reduce_tiling_arch35.{h,cpp}` |
| `op_kernel` | Device 侧 kernel 与 7 分支 DAG | `op_kernel/lp_norm_reduce_apt.cpp`、`op_kernel/arch35/{lp_norm_reduce_dag.h, lp_norm_reduce_tiling_key.h, lp_norm_reduce_tiling_struct.h}` |
| `op_graph` | 算子 IR（REG_OP）与图模式类型推导 | `op_graph/lp_norm_reduce_proto.h`、`op_graph/lp_norm_reduce_graph_infer.cpp` |
| `op_api` | **不交付**（见下方 ACLNNTYPE 说明） | 无 |

**op_host 职责细分**：

- `lp_norm_reduce_def.cpp`：OpDef 注册。属性默认值对齐 REG_OP 契约：`p` Int(2)、`axes` ListInt({})、`keepdim` Bool(false)、`epsilon` Float(1e-12f)；仅 `AddConfig("ascend950")`（平台隔离红线，无 A2/A3 配置）；`ExtendCfgInfo("opFile.value", "lp_norm_reduce_apt")` 与 kernel 源文件 `op_kernel/lp_norm_reduce_apt.cpp` 一一对应（构建系统按该名定位 kernel 源文件并按 binary dtype 注入 `DTYPE_X/DTYPE_Y` 宏）。输出 dtype 恒同输入（无 V2 的 x/y dtype 交叉配置）。
- `lp_norm_reduce_infershape.cpp`：InferShape 与 canndev `LpNormReduceInfer` 一致——axes 为空 → 全轴 reduce（keepdim=false 输出 0 维标量，true 所有维保留为 1）；负轴按 axis + rank(x) 归一；keepdim=true 归约维保留为 1，false 删除；重复 axes 不影响输出 shape（InferShape 层不排序不去重）。0 维输入 + axes 空 → 输出 0 维标量（storage shape 按 {1} 处理由 tiling 层承接）。
- `arch35/lp_norm_reduce_tiling_arch35.{h,cpp}`：Host tiling。读 Int 属性 `p`（`GetInt`，底层 int64，INT_MAX/INT_MIN 无溢出）做整数分派；axes 归一（负轴 +rank）+ 保序去重；**空输入 ±inf 检查**（totalNum==0 或任一归约维长度==0 且 p 为 INT_MAX/INT_MIN → `OP_LOGE` + `GRAPH_FAILED`，tiling 期更早失败）；调 atvoss `GetInputParam` + `Tiling4ReduceOp<Dag>` 完成切分；`GEN_REDUCE_TILING_KEY` 生成 TilingKey。**不做** V2 的 `ChechReduceAxisIsOne→P1` 捷径（该优化依赖"结果开 1/p 根"，V1 输出 Σ|x|^p ≠ |x|，照抄会算错）。

**op_kernel 职责细分**：

- `lp_norm_reduce_apt.cpp`：kernel 入口。`REGISTER_TILING_DEFAULT(optiling::LpNormReduceTilingData)` + `GET_TILING_DATA_WITH_STRUCT`；按 tiling data 构造 `ReduceSch` 模板实例并驱动 CopyIn → 计算 → 归约 → CopyOut 的框架流水。
- `arch35/lp_norm_reduce_dag.h`：7 个 p 分支（P0/P1/P2/P3/P_INF/P_NINF/P_OTHER）的计算 DAG，均为 V2 对应分支删除开根（Sqrt/Power-recp）与 epsilon 夹紧（Maxs）尾节点后的前缀子集。
- `arch35/lp_norm_reduce_tiling_key.h`：TilingKey 模板参数声明（TemplateNum 0..6）。
- `arch35/lp_norm_reduce_tiling_struct.h`：tiling data 结构 `{ ReduceOpTilingData reduceTiling; float p; }`（相对 V2 删去 recp 与 epsilon 字段）。

**op_graph 职责细分**：

- `lp_norm_reduce_proto.h`：算子目录内的 REG_OP 定义，与 ops-nn 仓 `common/inc/op_graph/op_nn_proto_extend.h` L2332-2339 已存在的 `REG_OP(LpNormReduce)`（与 canndev `math_ops.h` 逐字一致）保持一致，供 examples 构图直接 include；**不新增不修改**仓级 proto。
- `lp_norm_reduce_graph_infer.cpp`：`IMPL_OP(LpNormReduce).InferDataType(...)` 注册（`lp_norm_update` 先例同款形态）——输出 dtype = 输入 dtype（承接 spec `dtype_rule: y.dtype = x.dtype`）。

**ACLNN 接口生成路径**：ACLNNTYPE 配置为 **`aclnn_exclude`**（CMake 先例照 `norm/lp_norm_update`：`SUPPORT_COMPUTE_UNIT "ascend950"`、`SUPPORT_TILING_DIR "arch35"`、`OPTYPE lp_norm_reduce ACLNNTYPE aclnn_exclude`）。本算子无 aclnn 公开接口（canndev 侧仅有 level0 内部组合接口，REQUIREMENTS §3 判定不适配 aclnn），因此 **op_api/ 目录不交付任何手写或自动生成文件**，也不交付 L2/L0 接口；调用形态仅 GEIR 图模式。spec.yaml 无 `interface_binding` 字段，本节无 ACLNN 接口参数需要承接（不适用）。

### 2.2 开发视图

目录布局与 ops-nn 仓一致（`op_host/op_kernel/op_graph/tests/examples` + `arch35` 子目录），工程结构模板参照同仓 `norm/lp_norm_update`（GEIR-only 形态）+ `norm/lp_norm_v2`（atvoss ReduceSch 框架形态）：

```text
ops-nn/norm/lp_norm_reduce/
├── CMakeLists.txt                  # 照 lp_norm_update：SUPPORT_COMPUTE_UNIT=ascend950、
│                                   #   SUPPORT_TILING_DIR=arch35、ACLNNTYPE aclnn_exclude（无 aclnn）；
│                                   #   V2 的 DISABLE_IN_OPP TRUE 不采用（照 update）
├── README.md                       # 含负 p / axes 含 shape=1 维精度差 caveat（V2 同款口径）
├── examples/
│   ├── test_geir_lp_norm_reduce.cpp        # GEIR 图模式样例（照 test_geir_lp_norm_update.cpp 形态，
│   │                                       #   非 test_aclnn_*）
│   └── arch35/
│       └── test_geir_lp_norm_reduce.cpp
├── op_graph/
│   ├── CMakeLists.txt              # add_graph_plugin_sources()（两兄弟同款）
│   ├── lp_norm_reduce_proto.h      # 与 op_nn_proto_extend.h L2332 REG_OP 逐字一致（已存在，复用不新增）
│   └── lp_norm_reduce_graph_infer.cpp   # InferDataType：输出 dtype 恒同输入
├── op_host/
│   ├── lp_norm_reduce_def.cpp      # Int(2)/ListInt({})/Bool(false)/Float(1e-12f)；仅 AddConfig("ascend950")；
│   │                               #   ExtendCfgInfo("opFile.value","lp_norm_reduce_apt")；输出 dtype 恒同输入
│   ├── lp_norm_reduce_infershape.cpp   # 照 canndev LpNormReduceInfer（axes 空→全轴/负轴归一/keepdim）
│   └── arch35/
│       ├── lp_norm_reduce_tiling_arch35.h
│       └── lp_norm_reduce_tiling_arch35.cpp
├── op_kernel/
│   ├── lp_norm_reduce_apt.cpp      # REDUCE_TPL_PARAM + TemplateNum 7 分支 kernel
│   └── arch35/
│       ├── lp_norm_reduce_dag.h            # 7 分支 DAG（V2 对应分支删尾节点）
│       ├── lp_norm_reduce_tiling_key.h     # 照 V2（BIT_WIDTH=4，TemplateNum 0..6）
│       └── lp_norm_reduce_tiling_struct.h  # { ReduceOpTilingData reduceTiling; float p; }
└── tests/
    ├── CMakeLists.txt
    ├── assets/
    │   └── golden.py               # 7 分支语义 golden（numpy，含负 p/±inf/计数）
    ├── ttk/
    │   └── ttk_kernel_lp_norm_reduce.csv
    ├── st/                         # ST 交付件，对齐 lp_norm_update ST 形态
    └── ut/
        ├── op_host/
        │   ├── test_lp_norm_reduce_infershape.cpp
        │   └── arch35/
        │       └── test_lp_norm_reduce_tiling_arch35.cpp   # 照 V2 UT（含 ±inf 空输入报错断言）
```

**arch35 目录说明**：目标架构为 DAV_3510（arch35），tiling 与 kernel 架构相关代码（dag/tiling_key/tiling_struct/tiling 实现）只放 `arch35/` 子目录，无 base（A2/A3）kernel——平台隔离红线。dtype 分派不靠目录或 TilingKey 承载，而由 per-dtype binary（bfloat16/float16/float32 三条，x dtype ≡ y dtype）在 binary 匹配阶段完成；binary json 默认照 `lp_norm_update` 先例由构建系统生成（是否随仓提交 `op_host/config/ascend950/lp_norm_reduce_binary.json` 按仓门禁在实现期决定，DESIGN_PREP 风险 #7）。

**op_api 说明**：本算子 ACLNNTYPE 为 `aclnn_exclude` 且无 aclnn 公开接口，目录树中**不含 `op_api/`**（与同形态先例 `norm/lp_norm_update` 一致）——这不是交付缺省，而是调用形态裁剪的必然结果（REQUIREMENTS §3）。

### 2.3 运行视图

本节只描述运行期数据流；TilingKey/模板划分统一由 §3.2/§3.4 承接，此处不重复。

**总体数据流**：

```text
              ┌────────────────────── Host（图编译 / tiling 期） ──────────────────────┐
              │ 读 x shape/dtype + 属性 p/axes/keepdim                                │
              │ → axes 归一（负轴 +rank）+ 保序去重                                    │
              │ → 空输入 ±inf 检查（totalNum==0 或归约维长度==0 且 p=INT_MAX/INT_MIN   │
              │   → OP_LOGE + GRAPH_FAILED，不启动 kernel）                           │
              │ → 框架 GetInputParam + Tiling4ReduceOp：多核切分 + UB 切分 + pattern 判定│
              │ → 写 tiling data { ReduceOpTilingData + float p }，SetTilingKey        │
              └──────────────────────────────┬─────────────────────────────────────────┘
                                             ▼
              ┌────────────────────── Device（每 AI Core） ───────────────────────────┐
 GM x ──CopyIn──▶ UB 输入缓冲（ping-pong 双缓冲）                                      │
                     │ ① Cast 升精度：FP16/BF16 → FP32（P_INF/P_NINF 的 FP16 不升精度）│
                     ▼                                                               │
                 UB 计算缓冲 ② 逐元素变换（按 p 分支，见下表）                          │
                     │ ③ 归约 ReduceSum / ReduceMax / ReduceMin（框架内建多轴归约，    │
                     ▼    尾部对齐 padding 填单位元：Sum=0、Max/Min=极值）             │
                 UB 结果缓冲 ④ Cast 回原 dtype（RINT 舍入）                             │
 GM y ◀──CopyOut──┘                                                                  │
              └───────────────────────────────────────────────────────────────────────┘
```

**逐元素变换（②）按 p 分支的计算链**（±inf 经 INT_MAX/INT_MIN 映射传入，整数比较分派）：

| p 取值 | 计算链（Cast 之后） | 归约算子 |
| --- | --- | --- |
| INT_MAX（+inf 映射） | Abs → ReduceMax | ReduceMaxOp |
| INT_MIN（-inf 映射） | Abs → ReduceMin | ReduceMinOp |
| 0 | Compare(EQ 0) → Duplicate(0) → Select(0,1)（非零元素计数） | ReduceSumOp |
| 1 | Abs | ReduceSumOp |
| 2 | Mul(x,x) | ReduceSumOp |
| 3 | Abs → Mul → Mul | ReduceSumOp |
| 其他整数（含负 p） | Abs → Power(p) | ReduceSumOp |

**运行期内存使用情况**：

| 存储层次 | 使用情况 |
| --- | --- |
| GM | 输入 x（ND，任意阶，0 维按 storage shape {1} 处理）；输出 y 写回；workspace |
| UB | 容量 253952 B（248 KB，950PR/950DT 一致），tiling 期 `GetCoreMemSize(CoreMemType::UB)` 动态获取（禁止写死）。框架 ReduceSch 统一规划：`preBufSize + postBufSize + resBufSize + CACHE_BUF_SIZE(16KB)`，其中 basicBlock/resultBlock 由 tiling 按 UB 容量反推（basicBlock 上限 64KB），MTE2 输入缓冲含乒乓 ×2；P3/P_OTHER 分支额外按 `GetPowerTmpBufferFactorSize` 预留 Power tmpBuffer。各分支 UB 用量 ≤ 同族 V2 同分支同 dtype（DAG 为其前缀子集），由家族 binary 先例保证满足 |
| L1 | 不使用（reduce 框架计算全部在 UB 内完成） |
| workspace | 框架固定 16MB（仅 group 归约模式使用），无新增资源需求 |

**多核与边界行为**：

- 多核切分由框架按 `ReduceOpTilingData` 执行，核数 tiling 期经 `GetCoreNumAiv()` 动态获取（禁止写死）；多轴归约在框架内展开为嵌套循环处理，非连续维度由框架搬运机制处理。
- 流水线：框架内建 ping-pong 双缓冲与事件同步，CopyIn 与计算重叠，算子侧无需手工编排。
- 空 Tensor 路径：sum 类分支（P0/P1/P2/P3/P_OTHER）空输入走框架 Empty pattern，按填充值 0 直接写输出（sum 单位元）；±inf 空输入已在 tiling 期拦截（见上图 Host 段）；非归约维为 0（outSize==0）时不写输出。
- 确定性：并行切分与累加顺序由框架按 tiling 固定，同一 tiling 下相同输入产生相同输出（REQUIREMENTS §8.3）；P0/P_INF/P_NINF 为计数/选择语义，天然无累加顺序问题。

### 2.4 用户视图

本算子无 aclnn 接口，**仅支持 GEIR 图模式调用**，调用形态与 V1 兄弟算子 LpNormUpdate 对齐。不提供下表未承诺的任何调用入口：

| 调用方式 | 是否支持 | 说明 |
| --- | --- | --- |
| ACLNN 调用 | ✗ | 无公开 aclnn 入口（canndev 侧仅 level0 内部组合接口），不适配 |
| torch_npu 单算子 | ✗ | 未承诺 |
| torch.compile 入图 | ✗ | 未承诺 |
| GE 图模式-静态 shape | ✓ | GEIR 构图，样例 `examples/test_geir_lp_norm_reduce.cpp` |
| GE 图模式-动态 shape | ✓ | GEIR 构图；动态图 InferShape/InferDataType 由样例看护 |

**GEIR 图模式调用说明**：

- 通过算子 IR 构图：include `op_graph/lp_norm_reduce_proto.h`，使用 `REG_OP(LpNormReduce)` 定义（与仓级 `op_nn_proto_extend.h` 及 canndev 契约逐字一致）创建算子节点。
- 节点配置：输入 `x`（TensorType {DT_FLOAT16, DT_FLOAT, DT_BF16}，ND），输出 `y`（dtype/format 沿用输入）；属性 `p`(Int, 默认 2，±inf 经 INT_MAX=2147483647 / INT_MIN=-2147483648 映射传入)、`axes`(ListInt, 默认 {}，空表示全轴归约，负轴按 axis + rank(x) 归一)、`keepdim`(Bool, 默认 false)、`epsilon`(Float, 默认 1e-12f，reduce 段不参与计算，仅为对齐 REG_OP 契约保留)。
- 输出 shape 由 InferShape 按 axes/keepdim 推导（规则见 2.1 op_host 职责）；动态 shape 场景 InferShape/InferDataType 正确性由 GEIR 动态图样例端到端看护。
- 两段式计算链定位：本算子输出 Σ|x|^p（不开 p 次根、不夹 epsilon），开根与 epsilon 夹紧由同仓 `LpNormUpdate` 承担，用户在图中按 `LpNormReduce → LpNormUpdate` 组合使用。
