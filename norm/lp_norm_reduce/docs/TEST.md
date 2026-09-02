# LpNormReduce测试记录

## 验收范围

| 项目 | 内容 |
| --- | --- |
| 目标SoC | Ascend950PR、Ascend950DT（DAV_3510 / arch35） |
| dtype / format | FLOAT16、FLOAT、BFLOAT16 / ND |
| rank | 0–8，含动态shape/rank和空Tensor |
| 调用层 | GEIR、Kernel；无aclnn |
| 旧链语义 | Reduce只输出`sum(abs(x)^p)`等中间量，Update再完成根运算和epsilon下限 |

`p=0/1/2/3/其他非负int64/INT32_MAX/INT32_MIN`、轴规范化、keepdim、两类空Tensor、
有限负p拒绝和无穷空归约拒绝均在Host或设备用例中覆盖。Reduce的`epsilon`是ABI保留
属性，不参与数值计算。

## 编译、Host UT与覆盖率

Ascend 950 Kernel的FP16、FP32、BF16三种release binary均完成编译与打包；前轮包已部署并与
打包产物逐文件一致，本轮最终包未重复部署。Host定向回归共39例：27个tiling用例和12个
shape/dtype推导用例，39/39 PASS；新增用例验证含零维shape的非零维乘积上界不受零维位置影响。

干净打包和设备验证基于upstream/master
`fd5587d2402b9ae079b18206b04f2b7b82e1ef48`、本地CANN 9.2.0和TTK
`add_ops_onto_master@43498c47be784c0eb6a7d919d3a7b8ba3c898338`。提交前继续rebase到当时
最新master，并逐次审查该验证基线至最终merge-base的完整diff。最终源码在CANN 9.2.0上重新完成
LpNormReduce单算子出包；三种Kernel binary与正式泛化、精度及历史性能取数使用的已验证binary
逐字节一致。本轮新增的Host边界校验由39例Host UT覆盖，按必要测试原则不重复设备数值回归。
binary一致性只能证明Kernel代码未变化，不能替代三方性能的同输入证据。最终merge-base以Git历史为准。

| dtype | 最终`.o` SHA256 |
| --- | --- |
| BF16 | `320de6608727f767bc042fe1e363cf6eedf3837dc0ef600feb466d595428c5af` |
| FP16 | `0606c1221bc24f5a88f1a11f38c64602f39a244d912a2c92f92d92c00c7ac06c` |
| FP32 | `69688c00c9b8e3d850c427483d8d56eba487a63aa1a5a7bcebca0f3a8d7fe39f` |

| 指标 | LpNormReduce | 目标 | 结果 |
| --- | ---: | ---: | --- |
| 前轮生产Host行覆盖率 | 224/224 = 100% | >=80% | PASS（本轮新增分支由定向UT覆盖，未重复生成全量覆盖率报表） |
| 前轮生产Host函数覆盖率 | 26/26 = 100% | >=80% | PASS（函数集合未变化） |

```bash
bash /tmp/lp_norm_local_cann_env.sh bash build.sh \
  --ops=lp_norm_reduce --soc=ascend950 --opkernel -j8

bash /tmp/lp_norm_local_cann_env.sh bash build.sh -u --ophost \
  --cov --soc=ascend950 --ops=lp_norm_reduce -j8
```

## 正式设备、A100与GEIR结果

泛化、三方精度和GEIR用例在结果产生前冻结并记录manifest/SHA256，没有按结果筛除样本。
GEIR的NPU、CPU Golden和A100结果来自同次TTK的同一用例。历史200例Kernel性能虽然使用
release binary并统计`fold(G/N, 1.444)`，但NPU和A100输入由两套脚本分别生成且没有逐例输入摘要，
因此仅保留为工程观察数据，不作为正式同用例竞品性能验收。

| 验证项 | 用例数 | 结果 |
| --- | ---: | --- |
| release binary泛化 | 1143 | 1143/1143 PASS，全部`BINARY_MATCH`、memory OOB PASS；含原冻结1138例和可选属性缺省扩展5例 |
| NPU / CPU Golden / A100三方精度 | 120 | 120/120 PASS，mare/mere/rmse门槛通过 |
| NPU / A100历史性能 | 200 | 数值完整；均值21.886405，中位数4.962846，最小值0.956558，最大值655.393226；缺少同输入证据，不给正式PASS结论 |
| GEIR正式三方通路 | 100 | 100/100 PASS；均值4.962758，中位数5.050047，最小值0.847684，最大值10.414021 |
| 既有包GEIR回归 | 105 | 冻结100例及缺省属性5例均100% PASS，常量图、动态图各自全部PASS |
| 本轮原型去重必要验证 | 1 + 2项静态编译 | 当前安装包常量GEIR 1/1 PASS；TTK生成源及两个仓内GEIR示例语法编译PASS；动态图未因资料/CMake改动重跑 |
| `p=0`非空ST位级专项 | 12 | 12/12 PASS；含三dtype的65元素（FP32中间量260B）尾掩码用例 |
| p=4的Inf/NaN三dtype专项 | 3 | 3/3 PASS；release binary与OOB均通过 |
| `p/axes/keepdim/epsilon`缺省兼容专项 | 5 | release binary 5/5、GEIR常量图/动态图5/5 PASS；覆盖分别省略和四项同时省略 |
| `LpNormReduce -> LpNormUpdate`完整旧链 | 7 | 最新包按官方graph example编译，p=0/1/2/3/4/±inf共7/7 PASS |

`p=0`是离散计数，专项必须显式使用TTK CLI `--compare binary`；TTK结果中的内部比较标准名为
`binary_equal`。该专项覆盖三种dtype、尾块、大归约域和不同轴布局，不能用CSV容差字段替代。
一般浮点分支按`ops-precision-standard`的mixed tolerance验收。

设备回归使用的TTK分支为`add_ops_onto_master`，SHA
`43498c47be784c0eb6a7d919d3a7b8ba3c898338`。缺省属性专项将三方标杆的构造参数设为关键字
专用，避免省略前置属性时被测试框架位置错绑。完整旧链显式设置Reduce和Update的输出TensorDesc，
可覆盖客户旧图直接固化该链路的调用方式；本次只开发Reduce，链路测试复用仓库已有Update实现。

```bash
# p=0的12个非空ST点，必须使用位级比较
python3 -m ttk kernel \
  -i norm/lp_norm_reduce/tests/st/arch35/ttk_kernel_lp_norm_reduce_p0_exact_st.csv \
  -d=false -b=release --compare binary --run 3 --warmup false --seed 42 --pc=1 \
  --plugin norm/lp_norm_reduce/tests/assets

# 正式GEIR通路；用例文件、config和输出路径见工作区formal_validation/LpNormReduce
python3 -m ttk geir -i cases/invoke_geir_100_ttk.csv \
  -c=true -d=true -b=release --compare cross_check --xpu-perf \
  --run 3 --warmup false --seed 42 --pc=1 --task-prof=true \
  --config ttk.conf.yaml --plugin norm/lp_norm_reduce/tests/assets

# 完整旧链先由仓库官方graph example流程编译，再让7个场景在独立进程中执行
bash build.sh --run_example lp_norm_reduce graph \
  --example_name=lp_norm_legacy_chain --soc=ascend950
```

## 结论

- 主动兼容实现保持了旧`LpNormReduce`中间量语义，并由完整Update链路验证。
- Host、release binary、正式三方精度、GEIR静态/动态和完整旧链均通过。
- 历史200例Kernel性能没有同输入摘要，不能作为正式性能PASS；后续若验收该通路，只需补同用例性能证据，无需重跑无关泛化与精度。
- 本轮没有发生精度改码循环；优化后只执行受影响的必要定向回归。
