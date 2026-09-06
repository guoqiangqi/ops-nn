---
name: marndq-full-generalization-bugs
description: "MultiAddRmsNormDynamicQuant full泛化(~1144)跑到~1100停(环境重启);抓到2个single_row真bug(#1 UB溢出已修/#2 multi-add corruption待修);含恢复配方+一把重跑计划"
metadata: 
  node_type: memory
  type: project
  originSessionId: e0b03ac0-754a-4a70-954a-f992c2ad5259
  modified: 2026-07-23T08:15:05.608Z
---

# MultiAddRmsNormDynamicQuant full 泛化 + 2 个 single_row bug（0723，环境重启前存档）

配套 [[marndq-arch35-state]]。本条 = full 泛化(~1000规模,流水§4要求)的进度 + 抓到的 2 个真 bug + 环境恢复后一把重跑的计划。

## 为什么是 full 泛化(不是 36-case 子集)
流水 verification.md:68 硬要求**每算子 ~1000(800-1500)例**,36 是子集。用户点破缺口后补的。whitebox skill 未 tool 注册,我用其**方法**(源码派生全 tilingKey/分支/参数维度,我已分析)+ §4 recipe(少量边界+大量随机 seed 派生)直接生成。**§1.5 六项门禁必做**(我一开始跳了被用户抓,补做 6/6 过)。

## 泛化资产(都在)
- **用例生成器**:`ops-nn/norm/multi_add_rms_norm_dynamic_quant/tests/gen_full_generalization.py`(边界244+随机900→去重1144;`python3 gen_full_generalization.py 900 > marnd_full.csv`)。
- **门禁**:`scratchpad/gate_1_5.py`(§1.5 六项:shape合法/range覆盖/tilingKey全覆盖/attr有效/golden抽样可算/无冗余)。
- **批跑器/门禁/报告器**:已转存持久 `changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/generalization/harness/`(run_full_generalization.sh + gate_1_5.py + marnd_gen_func_xlsx.py;原scratchpad会被环境重启清)。批跑器=cap2替身:batch60,`--binary=release -d false --pc 8`,drain-check+watchdog+合并;gen_batch_driver.py本环境没有。结果落 `full_run/batch_*.csv`+checkpoint.log,合并成 `full_run/marnd_full_result.csv`(已存,1113行)。
- **分类报告器**:`harness/marnd_gen_func_xlsx.py`(桶:PASS/SEMANTIC(int8±1,浮点达标⟹int8≤±1良性)/COLLISION(NO_OUTPUT)/REAL_FAIL(浮点未达标);REAL_FAIL==0=功能100%)。
- TTK配方:`source cann-9.2.0/set_env.sh`;`PYTHONPATH=zl_tmp/ttk/ops-test-kit:$PYTHONPATH`(**追加**保tbe);`ASCEND_CUSTOM_OPP_PATH=zl_tmp/marnd_vendor/vendors/custom_nn`(TTK-ready含impl.dynamic,9.2.0/opp/vendors缺此→OPTILING_FAILURE);结果在 `bin_*` 列;**BINARY_MATCH×全部=确认跑部署binary非JIT**。

## ★抓到 2 个 single_row 真 bug(full泛化探顶的价值,36子集漏了)★
**停在 1113/1144(97%,环境重启)最终统计**:PASS 639 | int8±1良性 226 | **NO_OUTPUT(bug#1) 222** | **REAL_FAIL(bug#2) 26**(x1分布{2:3,3:11,4:8,5:4},D范围10715~13686)。两bug全在 key102(single_row)大D。功能判定=❌(REAL_FAIL≠0),修完两bug目标REAL_FAIL==0。

### bug#1:UB 溢出 → NO_OUTPUT 【已修+编译验证,待rebuild】
- **条件**:single_row(102) 且 D≥14506(D_align∈(14506,16320])。**现象**:内核 NO_OUTPUT。
- **根因**:`TrySingleRowTiling`(tiling_arch35.cpp:530)UB估算 `16*D_aligned+1024` 少算。single_row内核实际=inRowsQue4D+yQue2D+yOutQue2D+xBufFp32 4D+yBufFp32 4D+smoothBuf2D=**18*D**。参照add_rms_norm用16*D对(它没yOutQue),本算子multi-add加了yOutQue(y输出)+yBufFp32没更新估算。
- **已修**:`16 → 18`(tiling_arch35.cpp:530,加注释),compile-verified(make ophost_nn_tiling_obj)。修后D≥14506落split_reduce(103)。**待rebuild+redeploy生效**。

### bug#2:★不是bug!★ 是 golden 错 + PERF/SPLIT 偏离 A2 累加精度 【真机dump已定性】
**用户问"A2是什么累加序"一针见血,颠覆了结论。真机dump(marnd_dump.csv 3例)+读 A2/arch35 内核定死**:
- **A2 权威语义**(canndev `normal_kernel.h`L102-117 + `single_row_kernel.h`,带注释"1.将x1第一个tensor和x2相加 2.将x1剩余相加"):**全 fp32 累加**,`x=(x1[0]+x2)+x1[1]+...+x1[n-1]`(x2第二个加)。
- **真相**:arch35 **single_row(102)=fp32,精确匹配A2(0%超差)→ 一直是对的**;**PERF(100)/SPLIT(103)=fp16累加Σx1,偏离A2(0.25%超§5,~1LSB)**;**我的 golden.py 原来是fp16+错序 → 也错**。用错golden把对的(single_row)判失败、把偏的(PERF/SPLIT)判通过(俩一起fp16→对上)。
- **"26 REAL_FAIL"是假的**(golden错致),mare=9765是近零相对误差爆炸(§5坑);按§5判据(>1%元素超atol+rtol)single_row 0%、PERF 0.25%都<1% **本就不算真bug**。
- **已修**:`golden.py` 累加改 fp32+A2顺序(`x1[0]+x2`起,逐个to(f32)) → **验证现精确匹配 single_row NPU(max_diff=0)**✅。
- **PERF/SPLIT 处置**:**②(当前)** 不改VF,§5判据认<1%良性(golden已修+分类器用§5);**①(follow-up)** PERF/SPLIT/base 的 acc(`x1AccBuf_.Get<T_X>()`fp16)→fp32(VF重构,风险,重启后谨慎做)。single_row不动(已对)。

## 环境恢复后计划(用户:剩余+修完错误一把重跑)
1. **定位bug#2**:真机dump失败case → 根因 → 修 regbase_single_row.h(multi-add累加)。
2. **两bug一起rebuild**:bug#1(已改tiling)+bug#2(改kernel)→ `build.sh --pkg --soc=ascend950 --ops=multi_add_rms_norm_dynamic_quant`(protoc绕过见[[marndq-arch35-state]])→重装9.2.0 + 刷marnd_vendor(TTK用的)。
3. **一把重跑**:剩余~44例(1100-1143) + 所有失败case(bug#1的~220 NO_OUTPUT + bug#2的~26 REAL_FAIL)重跑,确认修后全PASS(bug#1→落103 PASS;bug#2→单行算对)。可从 marnd_full.csv 直接全量重跑(binary模式,已确认~15-20s/case,大case慢因golden CPU非JIT;1144全跑~4-5hr,或只挑失败+剩余~300例重跑更快)。
4. gen_func_xlsx出全量报告(目标REAL_FAIL==0)→更新07/交付件。

## 其他状态(已完成,见[[marndq-arch35-state]])
GE通路UT 33/33 PASS(op_host30+op_graph3);GE端到端test_geir待打通(用户要正途,install/config.ini已验正确,长超时RunGraph);精度三方8/8;inf/nan 2/2;perf融合GPU对标G/N过§7.1。**用户push源码现≥3文件**:infershape+tiling_arch35(GE fix+UB fix#1)+ 待修的kernel(bug#2)。**InferDataType检查项已固化进changwei-op-dev+同步myOpen**。
