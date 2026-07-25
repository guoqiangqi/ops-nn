#ifdef __CCE_KT_TEST__
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>

#include "kernel_operator.h"
#include "conv3d_backprop_input_vec_tiling.h"

using namespace AscendC;

static void initData(half* data, uint32_t size) {
    for (uint32_t i = 0; i < size; i++) {
        data[i] = static_cast<half>(((i % 7) - 3) * 1.0f / 10.0f);
    }
}

static void printTensor(const char* name, half* data, uint32_t n, uint32_t c,
                         uint32_t d, uint32_t h, uint32_t w) {
    printf("=== %s [%u,%u,%u,%u,%u] ===\n", name, n, c, d, h, w);
    for (uint32_t ci = 0; ci < c; ci++) {
        for (uint32_t di = 0; di < d; di++) {
            for (uint32_t hi = 0; hi < h; hi++) {
                printf("  [c=%u,d=%u,h=%u] ", ci, di, hi);
                for (uint32_t wi = 0; wi < w; wi++) {
                    printf("%.2f ", static_cast<float>(data[ci * d * h * w
                        + di * h * w + hi * w + wi]));
                }
                printf("\n");
            }
        }
    }
}

int main(int argc, char* argv[]) {
    SetKernelMode(KernelMode::AIV_MODE);

    printf("========== Conv3dBackpropInputVec CPU Test ==========\n");

    // Test scenario: small 3D conv backprop
    // gradOutput: [N=1, Co=1, Do=2, Ho=4, Wo=4] (NDHWC)
    // filter:     [Co=1, Ci=1, Dk=3, Hk=3, Wk=3]
    // stride:     [1,1,1,1,1], pad: [0,0,0,0,0,0]
    // Expected gradInput: [N=1, Ci=1, Di=4, Hi=6, Wi=6]

    uint32_t batch = 1;
    uint32_t gradOutC = 1;
    uint32_t gradOutD = 2;
    uint32_t gradOutH = 4;
    uint32_t gradOutW = 4;
    uint32_t gradInC = 1;
    uint32_t gradInD = 4;
    uint32_t gradInH = 6;
    uint32_t gradInW = 6;
    uint32_t kernelD = 3;
    uint32_t kernelH = 3;
    uint32_t kernelW = 3;
    uint32_t strideD = 1, strideH = 1, strideW = 1;
    uint32_t dilationD = 1, dilationH = 1, dilationW = 1;
    uint32_t padFront = 0, padBack = 0, padTop = 0;
    uint32_t padBottom = 0, padLeft = 0, padRight = 0;

    uint32_t gradOutSize = batch * gradOutC * gradOutD * gradOutH * gradOutW;
    uint32_t weightSize = gradOutC * gradInC * kernelD * kernelH * kernelW;
    uint32_t gradInSize = batch * gradInC * gradInD * gradInH * gradInW;

    half* gradOutput = (half*)GmAlloc(gradOutSize * sizeof(half));
    half* weight = (half*)GmAlloc(weightSize * sizeof(half));
    half* gradInput = (half*)GmAlloc(gradInSize * sizeof(half));
    memset(gradInput, 0, gradInSize * sizeof(half));

    initData(gradOutput, gradOutSize);
    initData(weight, weightSize);

    // 反向 padding
    int32_t padHDx = (kernelD - 1) * dilationD - padFront;
    int32_t padTDx = gradInD - gradOutD * strideD + padFront;
    int32_t padUDx = (kernelH - 1) * dilationH - padTop;
    int32_t padDDx = gradInH - gradOutH * strideH + padTop;
    int32_t padLDx = (kernelW - 1) * dilationW - padLeft;
    int32_t padRDx = gradInW - gradOutW * strideW + padLeft;
    padDDx = (padDDx + abs(padDDx)) / 2;
    padRDx = (padRDx + abs(padRDx)) / 2;

    uint32_t gradOutPadD = gradOutD * strideD + padHDx + padTDx;
    uint32_t gradOutPadH = gradOutH * strideH + padUDx + padDDx;
    uint32_t gradOutPadW = gradOutW * strideW + padLDx + padRDx;

    uint32_t dilatedHk = (kernelH - 1) * dilationH + 1;
    uint32_t dilatedWk = (kernelW - 1) * dilationW + 1;

    uint32_t dataPerBlock = 16;
    uint32_t alignedWo = ((gradOutW + dataPerBlock - 1) / dataPerBlock) * dataPerBlock;
    uint32_t alignedWoStride = ((gradOutW * strideW + dataPerBlock - 1) / dataPerBlock) * dataPerBlock;
    uint32_t alignedDilatedW = ((dilatedWk + dataPerBlock - 1) / dataPerBlock) * dataPerBlock;

    uint32_t wsSize = batch * gradOutC * gradOutPadD * gradOutPadH * gradOutPadW;
    half* workspace = (half*)GmAlloc(wsSize * sizeof(half));
    memset(workspace, 0, wsSize * sizeof(half));

    // TilingData
    optiling::Conv3dBackpropInputVecTilingData tilingData;
    tilingData.set_batch(batch);
    tilingData.set_gradOutC(gradOutC);
    tilingData.set_gradOutD(gradOutD);
    tilingData.set_gradOutH(gradOutH);
    tilingData.set_gradOutW(gradOutW);
    tilingData.set_gradInC(gradInC);
    tilingData.set_gradInD(gradInD);
    tilingData.set_gradInH(gradInH);
    tilingData.set_gradInW(gradInW);
    tilingData.set_kernelD(kernelD);
    tilingData.set_kernelH(kernelH);
    tilingData.set_kernelW(kernelW);
    tilingData.set_inputCo(gradOutC);
    tilingData.set_strideD(strideD);
    tilingData.set_strideH(strideH);
    tilingData.set_strideW(strideW);
    tilingData.set_dilationD(dilationD);
    tilingData.set_dilationH(dilationH);
    tilingData.set_dilationW(dilationW);
    tilingData.set_padFront(padFront);
    tilingData.set_padBack(padBack);
    tilingData.set_padTop(padTop);
    tilingData.set_padBottom(padBottom);
    tilingData.set_padLeft(padLeft);
    tilingData.set_padRight(padRight);
    tilingData.set_padHDx(padHDx);
    tilingData.set_padTDx(padTDx);
    tilingData.set_padUDx(padUDx);
    tilingData.set_padDDx(padDDx);
    tilingData.set_padLDx(padLDx);
    tilingData.set_padRDx(padRDx);
    tilingData.set_gradOutPadD(gradOutPadD);
    tilingData.set_gradOutPadH(gradOutPadH);
    tilingData.set_gradOutPadW(gradOutPadW);
    tilingData.set_dilatedHk(dilatedHk);
    tilingData.set_dilatedWk(dilatedWk);
    tilingData.set_dtypeBytes(2);
    tilingData.set_useWholeWindow(1);
    tilingData.set_blockDim(1);
    tilingData.set_blocksPerCore(1);
    tilingData.set_alignedWo(alignedWo);
    tilingData.set_alignedWoStride(alignedWoStride);
    tilingData.set_alignedDilatedW(alignedDilatedW);
    tilingData.set_dataPerBlock(dataPerBlock);

    char tilingBuf[1024];
    tilingData.SaveToBuffer(tilingBuf, 1024);

    printf("Running kernel...\n");
    ICPU_RUN_KF(conv3d_backprop_input_vec, 1,
                (uint8_t*)gradOutput, (uint8_t*)weight, (uint8_t*)gradInput,
                (uint8_t*)workspace, tilingBuf);

    printf("=== gradInput Results ===\n");
    // Print a summary (first few values)
    uint32_t printed = 0;
    for (uint32_t ci = 0; ci < gradInC && printed < 30; ci++) {
        for (uint32_t di = 0; di < gradInD && printed < 30; di++) {
            for (uint32_t hi = 0; hi < gradInH && printed < 30; hi++) {
                for (uint32_t wi = 0; wi < gradInW && printed < 30; wi++) {
                    uint32_t idx = ci * gradInD * gradInH * gradInW
                                 + di * gradInH * gradInW + hi * gradInW + wi;
                    float val = static_cast<float>(gradInput[idx]);
                    printf("  gradInput[%u][%u][%u][%u] = %.4f\n",
                           ci, di, hi, wi, val);
                    printed++;
                }
            }
        }
    }

    printf("========== Test Completed ==========\n");

    GmFree((void*)gradOutput);
    GmFree((void*)weight);
    GmFree((void*)gradInput);
    GmFree((void*)workspace);

    return 0;
}
#endif
