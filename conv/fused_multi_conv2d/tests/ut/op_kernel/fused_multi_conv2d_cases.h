/*
 * 泛化 shape 的测试用例表 —— kernel UT 和 host tiling UT 共用同一份。
 *
 * 挑选标准，每条都是有理由的：
 *
 *  1. **两条通路都跑得起来。** int8 的 C0 是 32、fp16 是 16，所以要同时成立就得
 *     ci % 32 == 0 且 cout1 % 32 == 0。表里每个 case 都满足，于是同一个形状可以
 *     在 int8 上验数值、在 fp16 上验搬运。
 *  2. **CPU 仿真的 512 KB L1 下成立。** 仿真把 L1 截在 512 KB
 *     （kernel_utils_mode_cpu.h:283），比真机的 1 MB 紧一倍。这里全部按 512 KB 选，
 *     真机上只会更宽松。
 *  3. **golden 的算量可控。** 每个 case 的 MAC 都在千万级以内，整表的
 *     CPU golden 可在单次 UT 中完成。大形状（288x112 那种）留给上板的
 *     harness，那边不需要 CPU golden 逐点比。
 *  4. **覆盖每一个会改变代码路径的维度：**
 *       kernel      1x1 / 2x2 / 3x3 / 5x5 / 7x7 / 1x3 / 3x1 / 3x5
 *       两层不同核  1x1>3x3、3x3>1x1、5x5>1x1、1x3>3x1、3x3>5x5
 *       stride      1/1、1/2、2/1、2/2
 *       pad         0、1、2、3，以及 H 和 W 不同值、两个卷积不同值
 *       batch       1 和 2（chunkTotal = n * nchunk 的那条路）
 *       通道        ci 32/64/96/128、cout1 32/96/128、cout2 16/32/48/96/128
 *       高宽        方的和非方的，16..64
 *       分带        hb=1（每个 band 一行）到 hb=24（整张图一个 band）
 *       L0B 折叠    权重装得下 L0B 的和装不下要按 K 折的都有
 *
 * 表里的 hb / chunk 数不写死 —— 它们由 tiling 现算，写死就又多了一份会漂移的
 * 真相。UT 只断言「tiling 算出来的和 kernel 算出来的是同一个」。
 */
#ifndef FUSED_MULTI_CONV2D_CASES_H
#define FUSED_MULTI_CONV2D_CASES_H

#include "fused_multi_conv2d_golden.h"

namespace fc2d_golden {

// bias / relu 两个开关在表里轮转，保证两种取值都被走到 —— 尤其是
//   bias  开  -> MMAD_BIAS，cmatrixSource = true，走 BT 表
//   bias  关  -> MMAD，cmatrixInitVal = true，L0C 清零
// 这两条是不同的指令组合，历史上 cmatrixSource 漏设就是在这里出的事。
inline const std::vector<Case>& AllCases()
{
    static const std::vector<Case> kCases = {
        // 末尾两列 kh2/kw2 是**conv2 的核**，留空（= 0）表示沿用 conv1 的 kh1/kw1。
        //  name                n   ci  hi  wi  cout1 cout2 kh1 kw1 s1 s2  pH1 pW1 pH2 pW2  bias  relu  kh2 kw2
        {"1x1 最小",            1,  32, 16, 16,   32,   16,  1, 1,  1, 1,   0,  0,  0,  0,  true,  true},
        {"1x1 s1/2",            1,  64, 32, 32,   64,   32,  1, 1,  1, 2,   0,  0,  0,  0,  false, true},
        {"3x3 基准 s1/2",       1,  32, 16, 16,   32,   16,  3, 3,  1, 2,   1,  1,  1,  1,  true,  true},
        {"3x3 s1/1",            1,  32, 24, 24,   32,   32,  3, 3,  1, 1,   1,  1,  1,  1,  false, true},
        {"3x3 s2/2",            1,  32, 32, 32,   32,   32,  3, 3,  2, 2,   1,  1,  1,  1,  true,  false},
        {"3x3 s2/1",            1,  32, 32, 32,   32,   48,  3, 3,  2, 1,   1,  1,  1,  1,  true,  true},
        {"2x2 无 pad",          1,  32, 33, 33,   32,   32,  2, 2,  1, 2,   0,  0,  0,  0,  false, true},
        {"3x3 大 cin",          1, 128, 16, 16,   32,   16,  3, 3,  1, 2,   1,  1,  1,  1,  true,  true},
        {"3x3 大 cmid",         1,  32, 16, 16,  128,   32,  3, 3,  1, 2,   1,  1,  1,  1,  true,  true},
        {"3x3 大 cout",         1,  32, 16, 16,   32,  128,  3, 3,  1, 2,   1,  1,  1,  1,  false, true},
        {"3x3 非方 48x16",      1,  32, 48, 16,   32,   32,  3, 3,  1, 2,   1,  1,  1,  1,  true,  true},
        {"3x3 非方 16x48",      1,  32, 16, 48,   32,   32,  3, 3,  1, 2,   1,  1,  1,  1,  true,  false},
        {"3x3 batch2",          2,  32, 16, 16,   32,   32,  3, 3,  1, 2,   1,  1,  1,  1,  true,  true},
        {"3x3 batch2 s1/1",     2,  32, 16, 16,   32,   16,  3, 3,  1, 1,   1,  1,  1,  1,  false, true},
        {"5x5 p2",              1,  32, 16, 16,   32,   32,  5, 5,  1, 2,   2,  2,  2,  2,  true,  true},
        {"5x5 s1/1 p2",         1,  32, 16, 16,   32,   16,  5, 5,  1, 1,   2,  2,  2,  2,  true,  true},
        {"7x7 p3",              1,  32, 16, 16,   32,   16,  7, 7,  1, 2,   3,  3,  3,  3,  false, true},
        {"1x3 横核",            1,  32, 32, 36,   32,   32,  1, 3,  1, 1,   0,  0,  0,  0,  true,  true},
        {"3x1 竖核",            1,  32, 36, 32,   32,   32,  3, 1,  1, 1,   0,  0,  0,  0,  true,  true},
        {"3x3 cout2=48",        1,  64, 16, 16,   64,   48,  3, 3,  1, 2,   1,  1,  1,  1,  true,  true},
        {"3x3 cout2=96",        1,  32, 16, 16,   32,   96,  3, 3,  1, 2,   1,  1,  1,  1,  false, false},
        {"3x3 ci=96",           1,  96, 16, 16,   32,   32,  3, 3,  1, 2,   1,  1,  1,  1,  true,  true},
        {"3x3 cmid=96",         1,  32, 16, 16,   96,   32,  3, 3,  1, 2,   1,  1,  1,  1,  true,  true},
        {"3x3 32x32",           1,  32, 32, 32,   32,   32,  3, 3,  1, 2,   1,  1,  1,  1,  true,  true},
        {"3x3 40x24",           1,  32, 40, 24,   32,   16,  3, 3,  1, 2,   1,  1,  1,  1,  false, true},
        {"3x3 64x16",           1,  32, 64, 16,   32,   16,  3, 3,  1, 2,   1,  1,  1,  1,  true,  true},
        {"3x5 混合核",          1,  32, 32, 32,   32,   32,  3, 5,  1, 2,   1,  2,  1,  2,  true,  true},
        {"3x3 pad 不对称",      1,  32, 32, 32,   32,   32,  3, 3,  1, 2,   1,  1,  0,  1,  true,  true},
        // cout2 不是 16 的整数倍 —— L0B 里一段 K 的跨距是 align16(cout2)，不是
        // cout2 本身。两条都刻意让 tilesPerChunk2 > 1（tileK2 < l0bChunkK2），
        // 否则 K 偏移永远是 0，跨距取错也看不出来。
        {"3x3 cout2=2 折K",     1,  32, 32, 32,   32,    2,  3, 3,  1, 1,   1,  1,  1,  1,  true,  true},
        {"3x3 cout2=18 折K",    1,  32, 16, 64,   32,   18,  3, 3,  1, 1,   1,  1,  1,  1,  false, true},
        // Ho2 == 1：行方向一点并行度都没有，只能按 W 分核。这两条是 wide1790
        // （5x1790 -> 3x1788 -> 1x256）缩到仿真跑得动的尺寸，拓扑一模一样：
        // conv2 的 stride 大于 kernel，一个 chunk 只出一行输出的一段列。
        {"按 W 分核 c2=2",      1,  32,  5, 200,   32,    2,  3, 3,  1, 7,   0,  0,  0,  0,  true,  true},
        {"按 W 分核 c2=32",     1,  32,  5, 200,   32,   32,  3, 3,  1, 7,   0,  0,  0,  0,  false, true},
        // The large per-segment M selects tileK1 < ci.  MTE2 can therefore
        // publish the first K tile's channel prefix, then append the remaining
        // C1 strips while the unchanged full-M MMAD is running.
        {"W-split channel fmap pipeline", 1, 128,  5, 1000, 32,    2,  3, 3,  1, 7,   0,  0,  0,  0,  true,  true},
        // 唯一一条同时满足「一个核连着跑多个 chunk」和「batch > 1」的形状，专门钉
        // 住 fm 预取跨图像边界那一格：chunkTotal=14、blockDim=7、chunksPerCore=2、
        // 每图 7 个 chunk，于是 7 % 2 != 0 —— 3 号核覆盖 chunk 6/7，它在 chunk 6 的
        // conv2 相位里预取的是**下一张图**第 0 个 band 的 fm。预取的 GM 基址算错
        // （少乘一个 xPlane，或者向前看的自增和循环尾的自增走岔）就是静默错数。
        // 其余 33 条里 chunksPerCore > 1 的只有两条，且都是 batch = 1。
        {"3x3 batch2 跨图预取",  2,  32, 14, 16,   32,   32,  3, 3,  1, 2,   1,  1,  1,  1,  true,  true},
        // ---- conv1 的 M 真正切成多块的两条。加它们之前**整张表的 conv1Tile.n 全是 1** ——
        // 于是「一个 M 子块的 fixpipe 和下一个子块的 mmad 同时在飞」这件事一次都
        // 没被走到，而 a16w8_target 上板跑的正是 conv1Tile.n = 6。
        //
        // 让 conv1Tile.n > 1 只有一条路：conv1MPerBand = midRows * wo1 要超过 mMax1，而 PickHb 的代价
        // 函数（rounds * midRows）总是挑最小的 midRows。所以只能把图拉宽 ——
        // 1x1 / stride 1 / 无 pad 时 midRows = 1，conv1MPerBand 就等于 wo1 本身。
        //
        // 两条形状分别钉住 L0C 的两个分支（见 shape.h 里 l0cStride 那段）：
        //   cout1 = 32  ->  l0c1 = 1024*32 = 32,768，装得下两个槽  -> **双缓冲**
        //                   int8/s8f16 conv1Tile.n = 2、a16w8 conv1Tile.n = 3，槽号真的在两个值之间翻
        //   cout1 = 128 ->  l0c1 = 512*128 = 65,536，正好占满 L0C  -> **单缓冲兜底**
        //                   （base / base_bias / wide1790 在真机上走的就是这一支，
        //                    所以这一支必须和这一笔之前逐字相同）
        //                   conv1Tile.n = 2，那个「开头永久扣住一个信用」的账要在这里对平
        // 双缓冲那条的 conv2 还是 conv2Tile.n = 2 —— conv2 一次占掉全部槽的那笔账同样要循环。
        //
        // 两条的 bias 取反：双缓冲那条带 bias（走 MMAD_BIAS + BT），单缓冲那条不带
        // （走 cmatrixInitVal 清零）—— 消费 fixFree 信用的那条 mmad 正好是这两种。
        {"1x1 超宽 c1=32 双缓冲", 1, 32,  8, 1040, 32,   16,  1, 1,  1, 1,   0,  0,  0,  0,  true,  true},
        {"1x1 超宽 c1=128 单缓冲",1, 32,  8,  528, 128,  16,  1, 1,  1, 1,   0,  0,  0,  0,  false, true},
        // ---- conv1 出口的**双重舍入**。整张表里唯一一条踩到 VREQ8 fp32 乘法的形状。
        //
        // golden 原来用 double 算 acc * scale，比硬件精确 —— 精确积落在 .5 边界
        // 旁边 2^-18 的那种点上，fp32 的乘法先把它压到正好 .5，round-half-to-even
        // 于是按偶数取整，和 double 差 1。这一条的 532,480 个 mid 元素里撞上 2 个
        // （ch24 row4 col349 和 ch42 row2 col172），这两个位置的**全部** cout2 通道
        // 都跟着偏：int8 出口 3 个点、s8f16 出口 26 个点。
        //
        // **不是「形状够大就一定撞上」**：上面那条 c1=128 的 mid 有 540,672 个，比
        // 这条还多，分歧点是 0。每条形状的 scale 和 acc 分布都不同，撞不撞得上没有
        // 别的判据 —— 所以这条形状**不能改**，改了就等于把这个舍入模型的回归删掉。
        // 机理和证据见 golden 的 Req8 上方那段，以及 movement UT 的
        // vreq8_rounds_in_fp32 探针（那条探针不依赖形状，是这个模型的直接判据）。
        {"1x1 超宽 c1=64 双重舍入", 1, 32,  8, 1040, 64,   16,  1, 1,  1, 1,   0,  0,  0,  0,  false, true},
        // ---- 唯一一条「tileK 必须被 L0B 压住」的形状。
        //
        // 加它之前整张表里没有任何形状让 PickTileK 的并列取大撞上 L0B 的上限，
        // 于是这一整类形状（M 很小 + K 很长 + cout 很大）会被 **无谓地** 拒掉，
        // 而一条 UT 都看不出来。真机上报回来的两个用例正是这一类：
        // ci=192 的 36x14，cout1/cout2 是 192/256 和 256/256，3x3。
        //
        // 这条形状为什么能踩到：k1 = 32*25 = 800，合法的 tileK 只有 {32, 160, 800}
        // （32 的整数倍且整除 800）。cout1 = 128 => L0B 装得下的最长一段
        // ckMax = 65536/128 = 512。M 只有 midRows*wo1 这么小，三个 tileK 都给出
        // nTiles = 1；并列取大会取到 800 > 512，而 PickL0bChunks 要求每段是 tileK
        // 的整数倍、每段又要进 L0B —— 于是必然失败。压住之后取 160，折成 5 段刚好。
        //
        // **它在旧代码上 int8 / fp16 / s8f16 三条通路全部报 RJ_L0B。** 所以它同时是
        // 这一笔的回归门禁：谁把 PickTileK 里那个 ckMax 去掉，三条通路会一起被
        // tiling 拒绝，host UT 立刻红。
        {"5x5 tileK 受 L0B 限", 1, 32,  8,  16, 128,  16,  5, 5,  2, 1,   2,  2,  2,  2,  true,  true},
        // ---- 权重按 L0B 段在 L1 里滚动的两条。
        //
        // 这个算子原来假定「权重比特征图小」，整套 w1 + w2 常驻 L1。上报的两个形状
        // （ci=192 的 36x14）把比例倒过来了：光两套权重就是 774 KiB / 1,032 KiB，
        // 后者是 1 MiB 的 98%。于是 tiling 多了一种摆法 —— L1 里只放**两个 L0B 段**，
        // 用到哪段搬哪段，下一段在 img2col/mmad 期间预取（shape.h 的 w1Stage/w2Stage）。
        //
        // **加这两条之前滚动在仿真里零覆盖**：38 条形状全都小，整套常驻一律装得下。
        // 而滚动新增了两个事件（wReady / wFree，L1 两个槽的信用），事件账写错的
        // 后果是 8 个核整齐停在一条 MTE1 指令上，**CPU 仿真里数值完全正确**。
        // 所以这两条是唯一能在本地抓到那类错误的东西 —— 不是抓挂死（仿真不建模
        // 流水），而是抓**槽号算错**：环只有两个槽，槽号取错就读到上一段的权重，
        // int8 / s8f16 两条通路立刻逐位不等。
        //
        //   c2=192 那条  ->  stage=0,1  只有 w2 滚 —— 用例二在真机 1 MiB 下走的正是这支
        //   c2=192 ci=64 那条 -> stage=1,1  两个环都滚，段数 10 和 20，
        //                       chunkTotal=6 所以每核一个 chunk（滚动的权重因此
        //                       只从 GM 读一遍，和整套常驻的前缀等价）
        {"5x5 w2 段滚动",       1, 32,  8,   8, 128, 192,  5, 5,  2, 1,   2,  2,  2,  2,  false, true},
        {"5x5 w1+w2 段滚动",    1, 64,  8,  12, 256, 192,  5, 5,  2, 2,   2,  2,  2,  2,  true,  true},
        // ---- 两层 kernel 大小**不同**的一组。
        //
        // 以前整个算子只有一对 kh/kw，1x1 接 3x3 这种组合根本表达不出来。分开之后
        // 每一处「窗口跨度」都要认准是哪一层的：
        //   midRows = stride2*(hb-1) + kh2      conv2 的窗口决定一个 band 要几行 mid
        //   xRows   = stride1*(midRows-1) + kh1 conv1 的窗口决定要灌几行 x
        //   wSubMax = (wseg-1)*stride2 + kw2    列方向同理，一层一个核
        //   k1 = Ci*kh1*kw1     k2 = Cout1*kh2*kw2
        // 写错任何一处的后果都是**静默错数**（窗口少一行 = 少算一圈，多一行 = 读到
        // 上一个 band 的残留），所以这一组每个方向都要有：
        //
        //   1x1>3x3   conv1 无 halo，重复计算全部来自 conv2 —— 这是最想要的组合
        //   3x3>1x1   反过来：midRows == hb，wSubMax == wseg，band 之间没有重叠
        //   5x5>1x1   conv1 的窗口比 conv2 大得多，xRows 和 midRows 差 4 行
        //   1x3>3x1   两层都非方，而且**转了 90 度** —— H 和 W 四个核两两不同，
        //             kh/kw 写串（拿 conv1 的 kw 去算 conv2 的列窗口）必然露馅
        //   3x3>5x5   conv2 的核更大，k2 = 32*25 = 800，tileK2 / L0B 走另一支
        {"1x1>3x3",             1,  32, 16, 16,   32,   32,  1, 1,  1, 1,   0,  0,  1,  1,  true,  true,  3, 3},
        {"1x1>3x3 s1/2",        1,  64, 32, 32,   64,   32,  1, 1,  1, 2,   0,  0,  1,  1,  false, true,  3, 3},
        {"3x3>1x1",             1,  32, 16, 16,   32,   32,  3, 3,  1, 1,   1,  1,  0,  0,  true,  true,  1, 1},
        {"3x3>1x1 s2/1",        1,  32, 32, 32,   32,   48,  3, 3,  2, 1,   1,  1,  0,  0,  false, true,  1, 1},
        {"5x5>1x1",             1,  32, 16, 16,   32,   16,  5, 5,  1, 1,   2,  2,  0,  0,  true,  true,  1, 1},
        {"1x3>3x1 转 90 度",    1,  32, 32, 32,   32,   32,  1, 3,  1, 1,   0,  1,  1,  0,  true,  true,  3, 1},
        {"3x3>5x5",             1,  32, 16, 16,   32,   32,  3, 3,  1, 1,   1,  1,  2,  2,  false, true,  5, 5},
    };
    return kCases;
}

} // namespace fc2d_golden

#endif // FUSED_MULTI_CONV2D_CASES_H
