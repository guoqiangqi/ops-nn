import numpy as np

def expand_and_pad_hw(gradOutput, paddingDx, stride, Ho, Wo):
    """vec方案中gradOutput HW展开"""
    Hop = Ho * stride[1] + paddingDx[2] + paddingDx[3]
    Wop = Wo * stride[2] + paddingDx[4] + paddingDx[5]
    workspace = np.zeros([Hop, Wop], dtype=gradOutput.dtype)
    for ho in range(Ho):
        for wo in range(Wo):
            h = paddingDx[2] + ho * stride[1]
            w = paddingDx[4] + wo * stride[2]
            workspace[h][w] = gradOutput[ho][wo]
    return workspace

def dilated_kernel_hw(weight, dilation, Hk, Wk):
    """vec方案中weight dilation展开"""
    if dilation[1] == 1 and dilation[2] == 1:
        return weight, Hk, Wk
    dilatedH = (Hk - 1) * dilation[1] + 1
    dilatedW = (Wk - 1) * dilation[2] + 1
    workspace = np.zeros([dilatedH, dilatedW], dtype=weight.dtype)
    for hk in range(Hk):
        for wk in range(Wk):
            workspace[hk * dilation[1]][wk * dilation[2]] = weight[hk][wk]
    return workspace, dilatedH, dilatedW

def pad_calc(Di, Do, Dk, stride, dilation, pad_front):
    """计算反向padding"""
    pad_h_dx = (Dk - 1) * dilation[0] - pad_front
    pad_t_dx = Di - Do * stride[0] + pad_front
    return pad_h_dx, pad_t_dx

def verify_gradInput():
    """python参考实现验证"""
    # 测试参数: 与test一致
    N, Co, Do, Ho, Wo = 1, 1, 2, 4, 4
    Ci, Di, Hi, Wi = 1, 4, 6, 6
    Dk, Hk, Wk = 3, 3, 3
    stride = [1, 1, 1]
    dilation = [1, 1, 1]
    pad = [0, 0, 0, 0, 0, 0]

    # 反向padding
    padHDx = (Dk - 1) * dilation[0] - pad[0]
    padTDx = Di - Do * stride[0] + pad[0]
    padUDx = (Hk - 1) * dilation[1] - pad[2]
    padDDx = Hi - Ho * stride[1] + pad[2]
    padDDx = (padDDx + abs(padDDx)) // 2
    padLDx = (Wk - 1) * dilation[2] - pad[4]
    padRDx = Wi - Wo * stride[2] + pad[4]
    padRDx = (padRDx + abs(padRDx)) // 2

    paddingDx = [padHDx, padTDx, padUDx, padDDx, padLDx, padRDx]

    print(f"paddingDx = {paddingDx}")

    Dop = Do * stride[0] + paddingDx[0] + paddingDx[1]
    Hop = Ho * stride[1] + paddingDx[2] + paddingDx[3]
    Wop = Wo * stride[2] + paddingDx[4] + paddingDx[5]

    print(f"gradOutputPad shape: {Dop}x{Hop}x{Wop}")

    # 创建测试数据
    np.random.seed(42)
    gradOutput = np.random.randn(N, Co, Do, Ho, Wo).astype(np.float32)
    weight = np.random.randn(Co, Ci, Dk, Hk, Wk).astype(np.float32)

    # 初始化gradInput
    gradInput = np.zeros([N, Ci, Di, Hi, Wi], dtype=np.float32)

    # 主循环 (对应vec方案的whole window)
    for n in range(N):
        for co in range(Co):
            for do in range(Do):
                # Step 1: HW展开
                gradOutputHWPadded = expand_and_pad_hw(
                    gradOutput[n][co][do], paddingDx, stride, Ho, Wo)

                for ci in range(Ci):
                    for dk in range(Dk):
                        # Step 2: weight dilation展开 + flip
                        cur_weight, dilatedHk, dilatedWk = dilated_kernel_hw(
                            weight[co][ci][dk], dilation, Hk, Wk)
                        cur_weight = cur_weight.reshape(-1)
                        cur_weight = np.flip(cur_weight, [0])

                        di = do * stride[0] + dk * dilation[0] - paddingDx[0]

                        if di < 0 or di >= Di:
                            continue

                        # Step 3: 滑窗乘加
                        for hi in range(Hi):
                            for wi in range(Wi):
                                cur_fmap = gradOutputHWPadded[
                                    hi:hi+dilatedHk, wi:wi+dilatedWk].reshape(-1)
                                if len(cur_fmap) == len(cur_weight):
                                    gradInput[n][ci][di][hi][wi] += np.sum(
                                        np.multiply(cur_fmap, cur_weight))

    print("=== Python Reference Result ===")
    for ci in range(Ci):
        for di in range(min(Di, 4)):
            for hi in range(min(Hi, 4)):
                vals = [f"{gradInput[n][ci][di][hi][wi]:.4f}" for wi in range(min(Wi, 6))]
                print(f"  gradInput[{ci}][{di}][{hi}] = " + ", ".join(vals))

    return gradInput

if __name__ == "__main__":
    result = verify_gradInput()
