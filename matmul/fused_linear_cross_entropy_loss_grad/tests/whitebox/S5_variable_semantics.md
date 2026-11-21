# S5 Variable Semantics — fused_linear_cross_entropy_loss_grad（A5 / DAV_3510）

> Step 5.1 产物。供 Step 5.2 编写 `S5_case_mapper.py`。事实来源：`S2P1_cases.json`、`S2P1_tiling_glossary.md`、`S2P1_route_dispatch_model.md`、`S2P1_operator_model.json`、`S2P1_low_configs.json`。

## 1. 接口与字段总览

输入（def.cpp 权威名，全部单 Tensor，无 TensorList）：

| 输入名 | param_type | dtype | rank（固定） | shape 语义 |
|---|---|---|---|---|
| grad | REQUIRED | float32（恒定） | 1 | [bt] |
| input | REQUIRED | float16/bfloat16 | 2 | [bt, h] |
| weight | REQUIRED | 与 input 同 | 2 | [v, h] |
| target_mask | REQUIRED | uint8（spec 权威） | 1 | [ceil(bt/8)]（LSB-first 位图，bit=1 ⟺ 越界，padding bit 置 1；spec.yaml:79-88/197）。注：def.cpp 注册含 DT_BOOL，但 spec dtype_set=[uint8] 且 kernel 按字节位图消费，BOOL 形态为注册残留、spec 域外，白盒用例统一 uint8 位图 |
| masked_target | REQUIRED | int64/int32 | 2→1 | [bt]（rank=1 一维 Tensor，取值域 [0, v)） |
| logits_max | OPTIONAL | float32 | 1 | memSave=true: [bt]；memSave=false: null（位置不提供） |
| sum_expLogits | OPTIONAL | float32 | 1 | memSave=true: [bt]；memSave=false: null |
| softmax | OPTIONAL | float32 | 2 | memSave=false: [bt, v]；memSave=true: null |

输出：

| 输出名 | param_type | dtype | rank | shape 语义 |
|---|---|---|---|---|
| input_grad_out | REQUIRED | 与 input 同 | 2 | [bt, h] |
| weight_grad_out | REQUIRED | 与 input 同 | 2 | [v, h] |

属性：`label_smoothing`（float，恒 0.0，aclnn 仅支持 0）。const_inputs：无（无 `.ValueDepend()` 输入）。

## 2. case_values 字段去向

| 字段 | 去向 | 规则 |
|---|---|---|
| memSave | inputs（softmax/logits_max/sum_expLogits 的 shape null 与否）+ meta | memSave=true → softmax.shape=null、logits_max.shape=[bt]、sum_expLogits.shape=[bt]；memSave=false → softmax.shape=[bt,v]、logits_max.shape=null、sum_expLogits.shape=null。OPTIONAL 位置不提供用 shape=null（schema §6）；两输出恒 REQUIRED，禁止 null |
| inDtype | inputs（input/weight dtype）+ outputs（两输出 dtype，sync_with input） | DT_FLOAT16→"float16"，DT_BF16→"bfloat16"。grad/logits_max/sum_expLogits/softmax 恒 "float32" |
| idxDtype | inputs（masked_target dtype） | DT_INT64→"int64"，DT_INT32→"int32" |
| bt | inputs/outputs 各第 0 维 | grad/masked_target/logits_max/sum_expLogits=[bt]；input/softmax/input_grad_out 第 0 维=bt |
| h | input/weight/两输出第 1 维 | input=[bt,h]，weight=[v,h]，input_grad_out=[bt,h]，weight_grad_out=[v,h] |

非 case_values 自由度（mapper 采样，写入 descriptor + meta 审计）：

| 自由度 | 采样规则 |
|---|---|
| v（weight.shape[0]） | path/shape case：从 {128, 256, 384, 512, 1024, 2048, 4096} 轮转采样（v≥128 约束，aclnn cpp:178-181；network case 直接取配置值）；全输入元素字节 < 1GiB 约束下与 bt/h 联动收缩 |
| target_mask dtype/形态 | 恒 uint8 位图（spec.yaml targetMask dtype_set=[uint8]，LSB-first；BOOL 为 def.cpp 注册残留、spec 域外，kernel 按字节位图消费），meta 记录 `target_mask_form="uint8"` |
| label_smoothing | 恒 0.0（唯一合法值） |

## 3. rank 覆盖目标

本算子接口 rank 完全固定，无 rank 泛化自由度：grad/target_mask/masked_target/logits_max/sum_expLogits 恒 rank=1，input/weight/softmax 恒 rank=2，两输出恒 rank=2。排除依据：aclnn `OP_CHECK_WRONG_DIMENSION`（aclnn cpp:150-162）逐输入校验 dim 数（grad=1、input/weight=2、targetMask=1、maskedTarget=1、softmax=2、inputGradOut=2、weightGradOut=2），任何其它 rank 触发 161002。故 rank 覆盖目标即上述固定 rank 集合（rank1 输入 5 个 + rank2 输入 3 个 + rank2 输出 2 个），每个 seed case 生成唯一 rank 组合的 descriptor，无需按 seed 分配 rank。

## 4. shape 泛化与反推

- shape 泛化自由度仅为维度取值（bt/h/v），rank 不变。low 档 shape case 在 seed case_values 之外对 v 轴轮转采样（第 2 节规则），bt/h 保持 seed 值以保 path witness 可反推。
- **空 tensor 边界变体（empty 种子设计）**：首个 path base case（RC0）额外生成一个 bt=0 边界变体并置于全部 shape case 首位（variant_kind=shape_boundary，meta 记录原 seed bt）。原因：Step 5.3 固定脚本 `s5_append_empty.py` 以首个 shape case 为种子、对每个输入名逐位置零生成 empty 变体；本算子全部输入形状联动（BT 必须跨输入一致），bt=0 种子使 7/8 个 empty 变体在接口约束下合法（走 aclnn host 侧空输入短路路径），weight 置零变体（V=0 且 softmax 已提供）按文档约束触发 161002 参数拒绝（"weight.shape[0] ≥ 128"，docs 使用说明）——该用例在执行器中按 `expected_result=param_rejected` 验收（校验行为覆盖）。memSave=false（RC0 的 memSave 值，不覆盖）。
- **执行预算收缩**：白盒用例需 NPU 实测 + CPU FP64 golden 对拍，shape case 维度施加执行预算：bt ≤ 256、v ≤ 2048、h ≤ 1024，且单 case 全输入元素字节 ≤ 8MiB。path/shape case 直接按上限截断（min(bt,256) 等，路由语义不变：bt==0/h==0 边界保持、v≥128 保持）；network case 按比例 s=min(1, 256/bt, 2048/v, 1024/h) 等比收缩后取整（bt'≥1 保序、v'≥128、h'≥16），原网络 shape 完整保留于 `S5_mapped_cases_network.json` 审计与 meta.network_name。
- 反推校验（descriptor → case_values）：`bt = grad.shape[0] == input.shape[0] == masked_target.shape[0]`；`h = input.shape[1] == weight.shape[1]`；`v = weight.shape[0]`；`memSave ⇔ softmax.shape == null`；`inDtype = input.dtype`；`idxDtype = masked_target.dtype`。meta 中冗余记录 `route`（branch/mode/tiling_key/kernel_path/path_id）供审计，不作为执行输入。
- 空 tensor 语义（Step 5.3 empty cases 消费）：bt=0 → grad [0]、input [0,h]、masked_target [0]、softmax [0,v]/null、logits_max [0]、sum_expLogits [0]、input_grad_out [0,h]；h=0 → input [bt,0]、weight [v,0]、input_grad_out [bt,0]、weight_grad_out [v,0]；v=0 → weight [0,h]、weight_grad_out [0,h]、softmax [bt,0]。weight_grad_out 为 REQUIRED 输出，空输出必须用含 0 维度 shape（如 [v,0]）表达，禁止 null（schema §6）。

## 5. output / attribute / const_inputs / network 映射

- outputs：`input_grad_out`/`weight_grad_out` 由 case_values + v 机械派生（第 1 节表）；dtype sync input；format 恒 ND。
- attributes：`{"label_smoothing": 0.0}` 写入所有 case。
- const_inputs：恒 `{}`。
- network case（source=network）：以 `S2P1_low_configs.json` 配置为真值：bt/v/h 从 shapes 解析（grad_shape[0]=bt、weight_shape=[v,h]）；memSave 由 softmaxOptional_shape 是否为 null 决定；inDtype 由 dtypes（float16→DT_FLOAT16/bfloat16→DT_BF16）；idxDtype/target_mask 形态由 layer_context 标注（int64/int32、bool/uint8）；meta.network_name=network_name。
- format：所有 descriptor 恒 "ND"（aclnn `OP_CHECK_FORMAT_NOT_ND`，aclnn cpp:38-42/117-134）。

## 6. 输出空/位置不存在区分声明

- 两输出 param_type 均 REQUIRED：任何 case（含 bt=0/h=0/v=0 空 tensor case）禁止 shape=null，空输出必须用含 0 维度 shape（[0,h]/[v,0]/[0,h] 等）表达（TTK (0,)）。
- logits_max/sum_expLogits/softmax 为 OPTIONAL：memSave=false 时 logits_max/sum_expLogits shape=null（位置不提供）；memSave=true 时 softmax shape=null。descriptor 保留，dtype/format 照常填写（schema §6）。
- 本算子不存在「branch 不产生 REQUIRED 输出数据」的场景：bt=0 时 weight_grad_out [v,h] 仍非空（数学结果全 0），input_grad_out [0,h] 为空 tensor；h=0 时两输出均为空 tensor。

## 7. data_range（high 档扩展策略摘要）与执行判定口径

详见 `S5_data_range_policy.json`。float 类输入（grad/input/weight/logits_max/sum_expLogits/softmax）全 8 档参与；target_mask（bool/uint8）仅 zero/all_ones/extreme（位语义输入，负数/极小值/inf/nan 无意义）；masked_target（int 索引，数学定义域 [0,v)）仅 zero/all_ones（extreme/negative 会产生越界索引，违反 docs 使用说明）。low 档全部 normal。

执行判定口径（供白盒执行器消费）：
- low 档（shape/empty，全 normal）：aclnn 两段式 SUCCESS + CPU FP64 golden 对拍（ST 同款混合容差/NaN-aware；bt=0 用例执行 weightGradOut 全 0 断言）；weight 置零 empty 变体按 `expected_result=param_rejected` 验收（aclnn 须返回 161002，参数校验行为覆盖）。
- high 档 range 变体（含非 normal data_range）：按 skill 定义为「信息性验证」，判定口径 = aclnn 两段式 SUCCESS（数据极端值/inf/nan 场景不做数值对拍）。
