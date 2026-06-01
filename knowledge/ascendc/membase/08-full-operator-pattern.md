# 完整算子实现模板

## Step 0：Tiling 数据（Host 端）

```cpp
struct AddCustomTilingData {
    uint32_t totalLength;  // 总元素数
    uint32_t tileNum;      // 每核 tile 数
};
```

## Step 1：Kernel 类定义

```cpp
template <typename T>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                  uint32_t totalLength, uint32_t tileNum) {
        // 1. 计算每核工作量
        this->blockLength = totalLength / GetBlockNum();
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;

        // 2. 绑定 GlobalTensor 到 GM 地址（按核偏移）
        xGm.SetGlobalBuffer((__gm__ T*)x + blockLength * GetBlockIdx(), blockLength);
        yGm.SetGlobalBuffer((__gm__ T*)y + blockLength * GetBlockIdx(), blockLength);
        zGm.SetGlobalBuffer((__gm__ T*)z + blockLength * GetBlockIdx(), blockLength);

        // 3. 初始化队列（双缓冲）
        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(T));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(T));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(T));
    }

    __aicore__ inline void Process() {
        int32_t loopCount = tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress) {
        LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
        DataCopy(xLocal, xGm[progress * tileLength], tileLength);
        inQueueX.EnQue(xLocal);

        LocalTensor<T> yLocal = inQueueY.AllocTensor<T>();
        DataCopy(yLocal, yGm[progress * tileLength], tileLength);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress) {
        LocalTensor<T> xLocal = inQueueX.DeQue<T>();
        LocalTensor<T> yLocal = inQueueY.DeQue<T>();
        LocalTensor<T> zLocal = outQueueZ.AllocTensor<T>();

        Add(zLocal, xLocal, yLocal, tileLength);

        outQueueZ.EnQue<T>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress) {
        LocalTensor<T> zLocal = outQueueZ.DeQue<T>();
        DataCopy(zGm[progress * tileLength], zLocal, tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe;
    static constexpr uint32_t BUFFER_NUM = 2;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::GlobalTensor<T> xGm, yGm, zGm;
    uint32_t blockLength, tileNum, tileLength;
};
```

## Step 3：核函数入口

```cpp
__global__ __vector__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                       AddCustomTilingData tiling) {
    KernelAdd<float> op;
    op.Init(x, y, z, tiling.totalLength, tiling.tileNum);
    op.Process();
}
```

## Step 4：Host 端调用

```cpp
add_custom<<<numBlocks, nullptr, stream>>>(xDevice, yDevice, zDevice, tiling);
aclrtSynchronizeStream(stream);
```

## Headers 引入

```cpp
#include "kernel_operator.h"
using namespace AscendC;
```
