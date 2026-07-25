#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class KernelConv3dBackpropInputVec {
public:
    __aicore__ inline KernelConv3dBackpropInputVec() {}

    __aicore__ inline void Init(GM_ADDR gradOutput, GM_ADDR weight, GM_ADDR gradInput,
                                GM_ADDR workspace, GM_ADDR tiling)
    {
        GET_TILING_DATA(tilingData, tiling);

        batch = tilingData.batch;
        gradOutC = tilingData.gradOutC;
        gradOutD = tilingData.gradOutD;
        gradOutH = tilingData.gradOutH;
        gradOutW = tilingData.gradOutW;
        gradInC = tilingData.gradInC;
        gradInD = tilingData.gradInD;
        gradInH = tilingData.gradInH;
        gradInW = tilingData.gradInW;
        kernelD = tilingData.kernelD;
        kernelH = tilingData.kernelH;
        kernelW = tilingData.kernelW;

        strideD = tilingData.strideD;
        strideH = tilingData.strideH;
        strideW = tilingData.strideW;
        dilationD = tilingData.dilationD;
        dilationH = tilingData.dilationH;
        dilationW = tilingData.dilationW;

        padHDx = tilingData.padHDx;
        padTDx = tilingData.padTDx;
        padUDx = tilingData.padUDx;
        padDDx = tilingData.padDDx;
        padLDx = tilingData.padLDx;
        padRDx = tilingData.padRDx;

        gradOutPadD = tilingData.gradOutPadD;
        gradOutPadH = tilingData.gradOutPadH;
        gradOutPadW = tilingData.gradOutPadW;
        dilatedHk = tilingData.dilatedHk;
        dilatedWk = tilingData.dilatedWk;
        useWholeWindow = tilingData.useWholeWindow;
        alignedWo = tilingData.alignedWo;
        alignedWoStride = tilingData.alignedWoStride;
        alignedDilatedW = tilingData.alignedDilatedW;
        blockDim = tilingData.blockDim;
        dtypeBytes = tilingData.dtypeBytes;

        uint32_t totalGradOut = batch * gradOutC * gradOutD * gradOutH * gradOutW;
        uint32_t totalWeight = gradOutC * gradInC * kernelD * kernelH * kernelW;
        uint32_t totalGradIn = batch * gradInC * gradInD * gradInH * gradInW;
        uint32_t totalWorkspace = batch * gradOutC * gradOutPadD * gradOutPadH * gradOutPadW;

        gradOutputGm.SetGlobalBuffer((__gm__ half*)gradOutput, totalGradOut);
        weightGm.SetGlobalBuffer((__gm__ half*)weight, totalWeight);
        gradInputGm.SetGlobalBuffer((__gm__ half*)gradInput, totalGradIn);
        workspaceGm.SetGlobalBuffer((__gm__ half*)workspace, totalWorkspace);

        // Pipe: 为vec展开和滑窗计算分配UB空间
        pipe.InitBuffer(inQueueGradOut, BUFFER_NUM, gradOutH * alignedWo * sizeof(half));
        pipe.InitBuffer(inQueueWeight, BUFFER_NUM, kernelH * alignedDilatedW * sizeof(half));
        pipe.InitBuffer(outQueueFmap, BUFFER_NUM, kernelH * alignedDilatedW * sizeof(half));
        pipe.InitBuffer(tmpBufOffset, alignedWo * sizeof(half));
        pipe.InitBuffer(tmpBufGradExp, gradOutH * alignedWoStride * sizeof(half));
        pipe.InitBuffer(tmpBufWeightDilated, kernelH * alignedDilatedW * sizeof(half));
        pipe.InitBuffer(tmpBufResult, (alignedDilatedW + 16) * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        // 清空 gradInput (workspace已由框架初始化为0)
        for (uint32_t ci = 0; ci < gradInC * kernelD; ci++) {
            for (uint32_t ih = 0; ih < gradInH; ih++) {
                for (uint32_t iw = 0; iw < gradInW; iw++) {
                    gradInputGm.SetValue(ci * gradInH * gradInW + ih * gradInW + iw, (half)0);
                }
            }
        }

        for (uint32_t n = 0; n < batch; n++) {
            for (uint32_t co = 0; co < gradOutC; co++) {
                for (uint32_t doIdx = 0; doIdx < gradOutD; doIdx++) {
                    // Step 1: gradOutput的HW展开 + padding → workspace
                    ExpandGradOutputHW(n, co, doIdx);

                    for (uint32_t ci = 0; ci < gradInC; ci++) {
                        for (uint32_t dk = 0; dk < kernelD; dk++) {
                            int32_t di = static_cast<int32_t>(doIdx) * static_cast<int32_t>(strideD)
                                       + static_cast<int32_t>(dk) * static_cast<int32_t>(dilationD)
                                       - padHDx;
                            if (di < 0 || di >= static_cast<int32_t>(gradInD)) {
                                continue;
                            }

                            if (useWholeWindow) {
                                ComputeWholeWindow(n, ci, co, doIdx, dk,
                                                   static_cast<uint32_t>(di));
                            } else {
                                ComputeNRow(n, ci, co, doIdx, dk,
                                           static_cast<uint32_t>(di));
                            }
                        }
                    }
                }
            }
        }
    }

private:
    __aicore__ inline void ExpandGradOutputHW(uint32_t n, uint32_t co, uint32_t doIdx)
    {
        // workspace偏移: [N, Co, Dop, Hop, Wop]
        uint32_t wsBase = (n * gradOutC + co) * gradOutPadD * gradOutPadH * gradOutPadW
                        + doIdx * gradOutPadH * gradOutPadW;

        // gradOutput偏移: [N, Co, Do, Ho, Wo]
        uint32_t goBase = (n * gradOutC + co) * gradOutD * gradOutH * gradOutW
                        + doIdx * gradOutH * gradOutW;

        // 方案step2: 申请UB grad (Ho*alignedWo)，从GM搬入
        LocalTensor<half> grad = inQueueGradOut.AllocTensor<half>();

        // 使用 DataCopy 整行搬运
        for (uint32_t ho = 0; ho < gradOutH; ho++) {
            uint32_t srcOff = goBase + ho * gradOutW;
            DataCopy(grad[ho * alignedWo], gradOutputGm[srcOff],
                     DataCopyParams{1, gradOutW * sizeof(half), 0, 0});

            // 用一个element写入workspace展开后的对应行
            for (uint32_t wo = 0; wo < gradOutW; wo++) {
                half val = grad.GetValue(ho * alignedWo + wo);
                uint32_t wsH = ho * strideH + padUDx;
                uint32_t wsW = wo * strideW + padLDx;
                workspaceGm.SetValue(wsBase + wsH * gradOutPadW + wsW, val);
            }
        }

        inQueueGradOut.FreeTensor(grad);
    }

    __aicore__ inline void ComputeWholeWindow(uint32_t n, uint32_t ci, uint32_t co,
                                               uint32_t doIdx, uint32_t dk, uint32_t di)
    {
        // weight偏移: [Co, Ci, Dk, Hk, Wk]
        uint32_t wBase = (co * gradInC + ci) * kernelD * kernelH * kernelW
                        + dk * kernelH * kernelW;

        // Step 2: weight dilation展开 → UB
        LocalTensor<half> weightDilated = tmpBufWeightDilated.Get<half>();
        weightDilated.SetZero(kernelH * alignedDilatedW);

        for (uint32_t kh = 0; kh < kernelH; kh++) {
            for (uint32_t kw = 0; kw < kernelW; kw++) {
                half wVal = weightGm.GetValue(wBase + kh * kernelW + kw);
                uint32_t dh = (kernelH - 1 - kh) * dilationH;
                uint32_t dw = kw * dilationW;
                weightDilated.SetValue(dh * alignedDilatedW + dw, wVal);
            }
        }

        // workspace偏移
        uint32_t wsBase = (n * gradOutC + co) * gradOutPadD * gradOutPadH * gradOutPadW
                        + doIdx * gradOutPadH * gradOutPadW;

        // Step 3: 滑窗乘加
        for (uint32_t hi = 0; hi < gradInH; hi++) {
            for (uint32_t wi = 0; wi < gradInW; wi++) {
                half result = 0;

                for (uint32_t dh = 0; dh < dilatedHk; dh++) {
                    int32_t wsH = static_cast<int32_t>(dh) + static_cast<int32_t>(hi);
                    if (wsH < 0 || wsH >= static_cast<int32_t>(gradOutPadH)) continue;

                    for (uint32_t dw = 0; dw < dilatedWk; dw++) {
                        int32_t wsW = static_cast<int32_t>(dw) + static_cast<int32_t>(wi);
                        if (wsW < 0 || wsW >= static_cast<int32_t>(gradOutPadW)) continue;

                        half wsVal = workspaceGm.GetValue(wsBase + wsH * gradOutPadW + wsW);
                        half wVal = weightDilated.GetValue(dh * alignedDilatedW + dw);
                        result = result + wsVal * wVal;
                    }
                }

                uint32_t giOffset = (n * gradInC + ci) * gradInD * gradInH * gradInW
                                  + di * gradInH * gradInW + hi * gradInW + wi;
                half current = gradInputGm.GetValue(giOffset);
                gradInputGm.SetValue(giOffset, current + result);
            }
        }
    }

    __aicore__ inline void ComputeNRow(uint32_t n, uint32_t ci, uint32_t co,
                                        uint32_t doIdx, uint32_t dk, uint32_t di)
    {
        // weight偏移
        uint32_t wBase = (co * gradInC + ci) * kernelD * kernelH * kernelW
                        + dk * kernelH * kernelW;

        uint32_t wsBase = (n * gradOutC + co) * gradOutPadD * gradOutPadH * gradOutPadW
                        + doIdx * gradOutPadH * gradOutPadW;

        for (uint32_t kh = 0; kh < kernelH; kh++) {
            uint32_t dh = (kernelH - 1 - kh) * dilationH;

            for (uint32_t wi = 0; wi < gradInW; wi++) {
                half wVal = weightGm.GetValue(wBase + kh * kernelW + wi % kernelW);

                int32_t hi = static_cast<int32_t>(dh);
                if (hi < 0 || hi >= static_cast<int32_t>(gradInH)) continue;

                half wsVal = workspaceGm.GetValue(wsBase + hi * gradOutPadW + wi);
                half product = wsVal * wVal;

                uint32_t giOffset = (n * gradInC + ci) * gradInD * gradInH * gradInW
                                  + di * gradInH * gradInW + hi * gradInW + wi;
                half current = gradInputGm.GetValue(giOffset);
                gradInputGm.SetValue(giOffset, current + product);
            }
        }
    }

private:
    uint32_t batch, gradOutC, gradOutD, gradOutH, gradOutW;
    uint32_t gradInC, gradInD, gradInH, gradInW;
    uint32_t kernelD, kernelH, kernelW;
    uint32_t strideD, strideH, strideW;
    uint32_t dilationD, dilationH, dilationW;
    int32_t padHDx, padTDx, padUDx, padDDx, padLDx, padRDx;
    uint32_t gradOutPadD, gradOutPadH, gradOutPadW;
    uint32_t dilatedHk, dilatedWk;
    uint32_t useWholeWindow;
    uint32_t alignedWo, alignedWoStride, alignedDilatedW;
    uint32_t blockDim;
    uint8_t dtypeBytes;

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueGradOut;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueWeight;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueFmap;
    TBuf<QuePosition::VECCALC> tmpBufOffset;
    TBuf<QuePosition::VECCALC> tmpBufGradExp;
    TBuf<QuePosition::VECCALC> tmpBufWeightDilated;
    TBuf<QuePosition::VECCALC> tmpBufResult;

    GlobalTensor<half> gradOutputGm;
    GlobalTensor<half> weightGm;
    GlobalTensor<half> gradInputGm;
    GlobalTensor<half> workspaceGm;
};

extern "C" __global__ __aicore__ void conv3d_backprop_input_vec(
    GM_ADDR gradOutput, GM_ADDR weight, GM_ADDR gradInput,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KernelConv3dBackpropInputVec op;
    op.Init(gradOutput, weight, gradInput, workspace, tiling);
    op.Process();
}
