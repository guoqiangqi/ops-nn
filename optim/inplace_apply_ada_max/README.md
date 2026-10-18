# InplaceApplyAdaMax

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR</term>   |     √    |
|  <term>Ascend 950DT</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     ×    |
|  <term>Atlas A2系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- **算子功能**：执行AdaMax优化器的单步参数更新。AdaMax是Adam优化器的变体，使用无穷范数 $L_{\infty}$ 代替二阶矩估计，对权重`var`、一阶矩`m`、无穷范数`v`进行更新。输出端口名 `var`/`m`/`v` 与输入同名（GE inplace 别名），框架将输出内存别名到输入内存，实现原地更新。

- **竞品对标**：
  - **TensorFlow**：公式对标 `tf.raw_ops.ApplyAdaMax` / `tf.raw_ops.ResourceApplyAdaMax`（Python 层为 `tf.keras.optimizers.Adamax`）——epsilon 加在分母 $v + \epsilon$，与 CANN 一致。TF 侧为单输出结构（Ref 版返回更新后的 var、Resource 版原地更新无返回值），本算子显式声明 var/m/v 三输出 inplace 别名，因此第三方数值参考仅覆盖 var 输出（m/v 由算子自身公式保证）。
  - **PyTorch**：`torch.optim.Adamax` 仅为 Python 优化器层实现（无 ATen native 算子），其 epsilon 加在 $|g|$ 上（分母不再加 epsilon），与 TensorFlow/CANN 的公式**不等价**，不作为数值对标 API。
  - InplaceApplyAdaMax 在 TF/PyTorch 中均无同名算子，为 CANN 自研演进算子（原型对齐 canndev `REG_OP(ApplyAdaMaxD)`）。

- **计算公式**：

  给定时间步 $t$ 的梯度 $g_t$，衰减系数 $\beta_1, \beta_2$，学习率 $lr$，数值稳定常数 $\epsilon$，以及外部传入的偏差校正因子 $\beta_1^t$：

  $$
  \begin{aligned}
  m_{t} &= \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot g_t \\
  v_{t} &= \max(\beta_2 \cdot v_{t-1},\ |g_t|) \\
  var_{t} &= var_{t-1} - \frac{lr}{1 - \beta_1^t} \cdot \frac{m_t}{v_t + \epsilon}
  \end{aligned}
  $$

  算子原型：9输入 + 3输出 (var/m/v，输出名与输入同名 = GE inplace 别名) + 1属性 (use_locking)。对齐 canndev `REG_OP(ApplyAdaMaxD)`。

## 参数说明

<table style="table-layout: fixed; width: 1500px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 600px">
<col style="width: 200px">
<col style="width: 170px">
</colgroup>
<thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出/属性</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>数据格式</th>
  </tr></thead>
<tbody>
  <tr>
    <td>var</td>
    <td>输入</td>
    <td>待更新的权重参数张量，对应公式中的var。1-8维ND格式。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>m</td>
    <td>输入</td>
    <td>一阶矩张量，对应公式中的m。shape/dtype必须与var一致。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>v</td>
    <td>输入</td>
    <td>无穷范数估计张量（$L_{\infty}$），对应公式中的v。shape/dtype必须与var一致。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta1_power</td>
    <td>输入</td>
    <td>偏差校正因子 $\beta_1^t$，由外部传入。必须为 scalar Tensor（推荐 shape 为 [1]，亦接受总元素数为 1 的 Tensor）。dtype 必须与 var 一致。须保证 $1 - \beta_1^t \neq 0$。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>lr</td>
    <td>输入</td>
    <td>学习率，对应公式中的lr。必须为 scalar Tensor（推荐 shape 为 [1]，亦接受总元素数为 1 的 Tensor）。dtype 必须与 var 一致。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta1</td>
    <td>输入</td>
    <td>一阶矩衰减系数 $\beta_1$，取值范围 [0, 1)。必须为 scalar Tensor（推荐 shape 为 [1]，亦接受总元素数为 1 的 Tensor）。dtype 必须与 var 一致。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta2</td>
    <td>输入</td>
    <td>无穷范数衰减系数 $\beta_2$，取值范围 [0, 1)。必须为 scalar Tensor（推荐 shape 为 [1]，亦接受总元素数为 1 的 Tensor）。dtype 必须与 var 一致。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>epsilon</td>
    <td>输入</td>
    <td>数值稳定常数 $\epsilon$，必须大于0。必须为 scalar Tensor（推荐 shape 为 [1]，亦接受总元素数为 1 的 Tensor）。dtype 必须与 var 一致。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>grad</td>
    <td>输入</td>
    <td>当前梯度 $g_t$，对应公式中的grad。shape/dtype必须与var一致。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>use_locking</td>
    <td>属性</td>
    <td>语义占位的bool属性，默认false。当前实现不强制互斥锁。</td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>var</td>
    <td>输出</td>
    <td>更新后的权重张量，与输入var共享Device内存（inplace别名）。shape/dtype与输入var完全相同。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>m</td>
    <td>输出</td>
    <td>更新后的一阶矩张量，与输入m共享Device内存（inplace别名）。shape/dtype与输入m完全相同。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>v</td>
    <td>输出</td>
    <td>更新后的无穷范数张量，与输入v共享Device内存（inplace别名）。shape/dtype与输入v完全相同。</td>
    <td>FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 约束说明

- **值域前提**：beta1、beta2 ∈ [0, 1)；epsilon > 0；须保证 $1 - \beta_1^t \neq 0$。值域为数学有效性前提，算子侧不做逐值拦截，超界取值（如 beta1 ≥ 1、epsilon ≤ 0）产生的更新结果不保证数值有效。
- **dtype 一致性**：9 个输入的 dtype 必须一致（var/m/v/grad 与五个标量输入同为 FLOAT 或同为 FLOAT16，标量不支持以低精度整型等传入），不一致或非法 dtype 时 Tiling 阶段拦截并上报 EZ0020。
- **shape 一致性**：var/m/v/grad 的 shape 必须完全一致，不一致时 Tiling 阶段拦截并上报 EZ0010；rank 仅支持 1-8 维，越界由 CANN 框架参数检查上报 E80012（Tiling 同段兜底拦截）。
- **标量输入**：beta1_power/lr/beta1/beta2/epsilon 必须为 scalar Tensor（推荐 shape [1]，接受总元素数为 1 的 Tensor，如 (1, 1)），否则 Tiling 阶段拦截并上报 EZ0010。
- **空 Tensor**：var/m/v/grad 支持 numel=0 的空 Tensor（Tiling 下发零工作量 tiling，输出与输入一致为空）；五个标量输入不支持空 Tensor（须恰含 1 个元素），shape 含 0 维时 Tiling 阶段拦截并上报 EZ0010。
- **动态 shape**：支持 -1（未知维度）与 -2（未知 rank）动态标记，由 InferShape 透传，Tiling 按实际 ShapeSize 切分。
- **必选输入缺失**：由 CANN 框架拦截并上报 E80001。
- **use_locking**：语义占位属性，当前实现不强制互斥锁（取 true/false 行为一致）。
- **数据格式**：仅支持 ND。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|--------|------|
| GE图模式 | [test_geir_inplace_apply_ada_max](examples/arch35/test_geir_inplace_apply_ada_max.cpp) | 通过[算子IR](op_graph/inplace_apply_ada_max_proto.h)构图方式调用InplaceApplyAdaMax算子。 |

### 样例构建与运行

以 [test_geir_inplace_apply_ada_max](examples/arch35/test_geir_inplace_apply_ada_max.cpp) 为例（GE IR 构图 + `ge::Session::RunGraph` 执行）：

1. **环境准备**：
   - 安装 CANN 开发套件（提供 GE 开发头文件与运行库），并将本算子包安装至 CANN 环境（`build.sh --pkg` 构建后安装至 `Ascend/opp/vendors/`）；
   - `source <CANN安装路径>/bin/setenv.bash` 配置环境变量（`ASCEND_HOME_PATH` 等）。

2. **头文件与库依赖**：
   - GE 头文件（`graph.h`、`types.h`、`tensor.h`、`ge_error_codes.h`、`ge_api_types.h`、`ge_api.h`、`array_ops.h`、`ge_ir_build.h`）位于 `<CANN安装路径>/compiler/include/`；
   - 算子原型头文件为本仓 [op_graph/inplace_apply_ada_max_proto.h](op_graph/inplace_apply_ada_max_proto.h)（样例以相对路径 `../../op_graph/` 引用）；
   - 链接库：`libgraph.so`、`libge_runner.so`（位于 `<CANN安装路径>/compiler/lib64/stub/`）与 `libgraph_base.so`（位于 `<CANN安装路径>/compiler/lib64/`）。

3. **编译**：CMake 工程写法可参考仓内通用指引 [quick_op_invocation](../../docs/zh/invocation/quick_op_invocation.md)（`find_library` 定位上述三个库 + `target_include_directories` 加入 `<CANN安装路径>/compiler/include` 与本算子目录）：

   ```bash
   mkdir build && cd build && cmake .. && make
   ```

4. **运行**：
   - 设备选择：样例读取环境变量 `ASCEND_DEVICE_ID` 作为 `ge.exec.deviceId`（未设置时默认为 1），并以 `ge.graphRunMode=1` 初始化 GE；
   - 运行命令：`export ASCEND_DEVICE_ID=<设备号> && ./<样例可执行文件>`；
   - 结果判读：样例内置 CPU 参考实现，逐 case 比对 var/m/v 三输出并打印 PASS/FAIL，全部通过时进程返回 0。
