# Tiling 变量含义表

> 算子：lp_norm_reduce
> 数据来源：tiling 源码变量提取

| tiling_var | semantic_name | category | type | desc | shape_contribution |
|------------|--------------|----------|------|------|--------------------|
| `axesEmpty_` | axes_empty_flag | input_variable | bool | axes 属性为空/缺省时置 true（tiling L336-338）→ reduceAxis_ 填全部轴（全轴归约）；参与空输入 ±inf 报错域判断（L411 C8：axesEmpty_ && totalNum==0）。不影响 op 级 7 分支划分（axes 语义进框架 pattern 选择）。 | - |
| `p_` | p_attr | input_variable | int64_t | 属性 p（Int，GetInt 返回 int64，tiling L380-381）：INT_MAX(2147483647)→+inf 映射 P_INF、INT_MIN(-2147483648)→-inf 映射 P_NINF、0/1/2/3 各独立分支、其余整数（≥4 及负 p，不含 ±inf 映射值）→P_OTHER；缺省 P_DEFAULT=2（L61）落 P2。决定 TemplateNum（key 分量）与 kernel 7 分支。 | - |
| `xDtype_` | x_dtype | input_variable | enum | 输入 x 的 ge::DataType（tiling L289），合法域 {DT_FLOAT16, DT_BF16, DT_FLOAT}（L300 白名单 C2）；y dtype 恒等于 x（L295 C1）。dtype 不进 TilingKey（tiling_key.h L20，per-dtype binary 承载，运行时跨 dtype key 一致），但决定 tiling 侧 Dag 实例化（FP16/BF16→Dag<half,...> 2 字节、FP32→Dag<float,...> 4 字节）与 kernel 侧 P_INF/P_NINF 的 GetPromoteType 升精度选择。 | - |
| `key_.reduceTiling.batchInvariant` | batch_invariant_flag | caller_option | bool | 确定性执行 level==3（BATCH_INVARIANT_LEVEL，tiling L65/L251）时置 1，进 TilingKey bit[1]；由调用方执行模式（确定性计算配置）控制，与算子输入无关；正交于 7 分支，不产生独立 op 路径（V2 先例）。 | - |
| `key_.reduceTiling.isContiguous` | is_contiguous_flag | internal_variable | bool | 框架判断输入是否连续的 key 分量（委托 atvoss ReduceSch），占 TilingKey bit[0]（tiling_key.h L17 注释）。 | - |
| `key_.reduceTiling.loopARCount` | loop_ar_count | internal_variable | uint32_t | 框架按 shape 计算的 AR 循环数 key 分量（委托 atvoss ReduceSch），占 TilingKey bit[10:18)（tiling_key.h L17-18 注释字段序）。 | - |
| `key_.reduceTiling.loopInnerARCount` | loop_inner_ar_count | internal_variable | uint32_t | 框架按 shape 计算的内层 AR 循环数 key 分量（委托 atvoss ReduceSch），占 TilingKey bit[18:26)（tiling_key.h L17-18 注释字段序）。 | - |
| `key_.reduceTiling.patternID` | reduce_pattern_id | internal_variable | uint32_t | 归约 pattern 编码（Empty/A/AR/ARA/ARAR/ARARARAR/ARARARARA 等，tiling_key.h L34-65 ASCENDC_TPL_SEL），由框架 DoReduceTiling 按 shape/axes 决定（委托 atvoss ReduceSch，Tiling4ReduceOp 内部），占 TilingKey bit[2:10)；影响运行时 key 低 26 位与 tiling data，不影响 op 级 7 分支划分。 | - |
| `key_.templateNum` | template_num | internal_variable | uint32_t | p 分派分支编码：Handle* 内 templateNum_ = TEMPLATE_*（dag.h L35-41：P0=0/P1=1/P2=2/P3=3/P_NINF=4/P_INF=5/P_OTHER=6），tiling L280 传递、L76 进 GEN_REDUCE_TILING_KEY；为 TilingKey 的 TemplateNum 分量（bit[26:30)，4bit，tiling_key.h L26/L31-32），是 op 侧唯一控制的 key 选择子（本 path_config 的 tiling_key 字段即该分量），kernel 侧 if constexpr 按其分派。 | - |
