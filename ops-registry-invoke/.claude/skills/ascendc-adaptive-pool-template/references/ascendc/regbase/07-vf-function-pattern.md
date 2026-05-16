# VF 函数编程模式与完整示例

## Regbase 编程总模式

1. **标准 AscendC Kernel 结构**：使用 `TPipe`、`TQue`、`GlobalTensor<T>`、`LocalTensor<T>` 管理 GM ↔ UB 数据搬运。
2. **提取原始 UB 指针**：通过 `LocalTensor<T>::GetPhyAddr()` 获取。
3. **通过 `asc_vf_call<>()` 调用 VF 函数**：传递原始 UB 指针。
4. **VF 函数内部**（标记为 `__simd_vf__`）：编写基于寄存器的循环。

## 完整示例：向量加法

```cpp
#include "kernel_operator.h"
using namespace AscendC;

// Step 1: 定义 VF 函数（__simd_vf__ 属性是关键的）
template <typename T>
__simd_vf__ inline void AddVF(__ubuf__ T* dstAddr, uint32_t inner,
                               uint32_t outter, uint32_t repeatTimes,
                               uint32_t oneRepeatSize)
{
    AscendC::Reg::MaskReg mask =
        AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::RegTensor<T> srcReg;
    AscendC::Reg::RegTensor<T> dstReg;

    for (uint16_t i = 0; i < outter - 1; ++i) {
        for (uint16_t j = 0; j < repeatTimes; ++j) {
            AscendC::Reg::LoadAlign(srcReg,
                dstAddr + i * inner + j * oneRepeatSize);
            AscendC::Reg::LoadAlign(dstReg,
                dstAddr + (i + 1) * inner + j * oneRepeatSize);
            AscendC::Reg::Add(dstReg, dstReg, srcReg, mask);
            AscendC::Reg::StoreAlign(
                dstAddr + (i + 1) * inner + j * oneRepeatSize, dstReg, mask);
            AscendC::Reg::LocalMemBar<
                AscendC::Reg::MemType::VEC_STORE,
                AscendC::Reg::MemType::VEC_LOAD>();
        }
    }
}

// Step 2: 标准 AscendC Kernel 类
template <typename T>
class Kernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                                 uint32_t inner, uint32_t outter,
                                 AscendC::TPipe* pipeIn) { /* ... */ }

    __aicore__ inline void CopyIn() {
        AscendC::LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
        AscendC::DataCopy(xLocal, xGm, count);
        inQueueX.EnQue<T>(xLocal);
    }

    __aicore__ inline void Compute() {
        AscendC::LocalTensor<T> xLocal = inQueueX.DeQue<T>();
        AscendC::LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();
        AscendC::DataCopy(yLocal, xLocal, inner * outter);

        __ubuf__ T* dstAddr =
            reinterpret_cast<__ubuf__ T*>(yLocal.GetPhyAddr());
        constexpr uint32_t oneRepeatSize =
            AscendC::GetVecLen() / sizeof(T);
        uint16_t repeatTimes =
            AscendC::CeilDivision(inner, oneRepeatSize);

        // *** 关键：VF 调用触发基于寄存器的计算 ***
        asc_vf_call<AddVF<T>>(dstAddr, inner, outter,
                               repeatTimes, oneRepeatSize);

        outQueueY.EnQue<T>(yLocal);
    }

    __aicore__ inline void CopyOut() {
        auto zLocal = outQueueY.DeQue<T>();
        AscendC::DataCopy(zGm, zLocal, count);
        outQueueY.FreeTensor(zLocal);
    }

    __aicore__ inline void Process() {
        CopyIn(); Compute(); CopyOut();
    }

private:
    AscendC::TPipe* pipe;
    AscendC::GlobalTensor<T> xGm, yGm, zGm;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueueX;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outQueueY;
};
```
