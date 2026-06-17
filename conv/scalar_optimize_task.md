# conv2d_v2 scalar优化任务

## case场景
conv2dv2算子中，存在如下几个有代表性的case(format都是NCHW，数据类型都是bf16):

| case | fmap | weight | strides | dilations | pads | groups |
|------|------|--------|---------|-----------|------|--------|
| 1 | (1,256,257,257) | (256,256,3,3) | (1,1,2,2) | (1,1,1,1) | (0,0,0,0) | 1 |
| 2 | (1,512,129,129) | (512,512,3,3) | (1,1,2,2) | (1,1,1,1) | (0,0,0,0) | 1 |
| 3 | (1,640,32,32) | (640,640,3,3) | (1,1,1,1) | (1,1,1,1) | (1,1,1,1) | 1 |
| 4 | (1,1280,16,16) | (1280,1280,3,3) | (1,1,1,1) | (1,1,1,1) | (1,1,1,1) | 1 |
| 5 | (1,2560,16,16) | (1280,2560,3,3) | (1,1,1,1) | (1,1,1,1) | (1,1,1,1) | 1 |
| 6 | (1,1280,32,32) | (1280,1280,3,3) | (1,1,1,1) | (1,1,1,1) | (1,1,1,1) | 1 |
| 7 | (1,640,64,64) | (640,640,3,3) | (1,1,1,1) | (1,1,1,1) | (1,1,1,1) | 1 |
| 8 | (1,960,64,64) | (320,960,3,3) | (1,1,1,1) | (1,1,1,1) | (1,1,1,1) | 1 |
| 9 | (1,640,64,64) | (320,640,3,3) | (1,1,1,1) | (1,1,1,1) | (1,1,1,1) | 1 |

当前这些case在当前代码的tiling决策下，都是属于相同的一种场景，这种场景的特点如下（他们的tilingKey都是501）：
1. mL1、mL0全载
2. nL1、nL0全载
3. k方向在L1和L0都有切分
4. L1/L0全开double buffer

这种场景下，由于k轴的切分，weight和fmap都无法全载。
经过实测，这些case所代表的场景属于scalar bound，需要通过优化scalar来优化算子性能。

## 当前现状
- tilingkey_501.md文件是对前述casae场景的详细分析，文件中对该场景的相关代码和执行将了路径进行了分析，并依据skills /ascendc-performance-best-practices 的流程对潜在的优化方案进行了探索。
- scalar_optimize_501.md和scalar_optimize_final.md两个文件是基于tilingkey_501.md作出的更深入的优化方案。这两个方案都依据skills /ascendc-performance-best-practices 的流程给出了详细的分析和方案设计。
- 路径/home/wufeiqi/code/wfq/conv_demo下有两个项目，golden_demo_v2和optimize_demo_v2。
  - golden_demo_v2是依据ops-nn仓库的master分支中conv2d_v2算子在tilingkey=501场景下的核心kernel逻辑生成的可独立运行前述9个case的golden，还原了ops-nn中conv2d_v2算子在tilingkey=501场景下的kernel执行逻辑，作为优化方案的对比基线存在。
  - optimize_demo_v2是依据scalar_optimize_final.md方案生成的该场景下的算子demo，可以认为是基于golden_demo_v2进行的修改，应用了scalar_optimize_final.md方案中所描述的优化点。
- perf_comparision.md中golden_demo_v2和optimize_demo_v2的实际运行结果对比。
- ops-nn仓中的一个[pr](https://gitcode.com/cann/ops-nn/pull/5666/diffs)做了这样一件事情：把AI生成的某种特定场景下的conv2d_v2的kernel模板，通过分支选择的方式补充到了conv2d_v2的主线代码中。该pr已经获取到了本地。
- 本项目当前所在分支（路径：/home/wufeiqi/code/wfq/ops-nn，分支：scalar_optimize）的主要commit:"add scalar opt kernel"，是参考pr5666，将optimize_demo_v2所实现的优化方案应用到ops-nn仓库中的一个实践，这个实践还没有完成。
  - 请注意kernel的Init和Process方法签名的区别。
  - 可以观察到，tiling相关的修改就是增加了一个tilingkey字段
  - kernel相关代码相关修改主要在于conv2d_v2.cpp入口处的分支添加和tilingkey模板中相应在增新增字段的添加

## 任务目标
本任务的终极目标，是针对以前文9个case为代表的tilingkey=501的conv2d_v2算子场景，对conv2d_v2进行scalar优化，并将优化结果以新kernel的形式进行呈现（即参考pr5666），在入口和tiling处新增分支选择来使得该场景case能够走入新kernel中。
为了达成最终目标，你的任务流程需要至少包含以下内容：
- [ ] 理解pr5666中，将新的kernel模板应用到ops-nn仓库中的方式
- [ ] 分析optimize_demo_v2代码和commit:"add scalar opt kernel"的代码，判断该commit是否已经正确地将optimize_demo_v2的内容应用到了ops-nn中
- [ ] 正确且完备地将optimize_demo_v2的内容应用到ops-nn仓库中
- [ ] 你需要检查在应用过程中，优化项是否有遗漏，如果有遗漏需要修正
- [ ] **你需要保证应用后的代码编译通过**
- [ ] 在编译通过的基础上，进一步探索是否存在该场景下的性能优化方案，将优化方案写到一个新的md文件中。

## 任务要求
执行过程尽量多调用当前已存在的skills，特别需要通过`/ascend-task-focus`来聚焦任务。
你需要合理地规划和使用子agent以达成更以优目的。


**！！注意！！**
**记住你的核心目标是scalar优化**





后续交流：
请再次确认一下，添加scalar_opt_kernel这个新的kernel模板后，相应的tiling内容添加是否有缺漏，kernel入口分支是否准确。注意到conv2d_v2_tilingkey.h中，每个类似“#define CONV2D_COMMON_DMA_SEL()”的宏定义都是一个tilingkey模板，每个模板在宏展开后都有相同的key，每个模板的取值范围是这些key在ASCENDC_TPL_UINT_SEL中描述的取值范围的组合。新增tilingkey字段时，这些模板一般都要新增相应的默认字段。这些模板各自的值域范围互不交叉，这些模板的并集就是整个conv2d_v2算子的tilingkey值域。当前看CONV2D_SCALAR_OPT_SEL的用法似乎不是很正确，请你仔细理解tilingkey模板的概念与含义，深入思考新增一个kernel模板时该怎么设置tilingkey。并修正内容，可以继续参考pr5666，但pr5666如果存在tilingkey设置错误，你需要能够发现，且不要将错误用法用在本任务中。

这块新增是kernel部分的tilingkey代码，和op_host的tiling部分代码能对应上吗？op_host的tiling决策的结果最终是需要能够落在tilingkey模板中的，不然运行时会出现找不到kernel的报错。