/**
 * MaskedScatter 算子核函数实现
 *
 * 功能：根据布尔掩码张量 mask，将 updates 张量的元素按顺序散布到
 *       输入张量 x 中 mask 为 True 的位置，返回更新后的张量 y
 *
 * 算子语义：
 *   y = x.clone()
 *   y[mask] = updates[:mask.sum()]
 *
 * tilingkey 分支：
 *   tilingkey=0: updates 为标量（元素数为1），所有 mask==True 位置填同一个值
 *   tilingkey=1: updates 为张量，按 mask 中 True 的顺序依次取值
 */

#ifndef MASKED_SCATTER_H
#define MASKED_SCATTER_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "masked_scatter_tiling_data.h"
#include "masked_scatter_tiling_key.h"

namespace NsMaskedScatter {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t ALIGN_BYTES = 32;

template <typename T>
class MaskedScatter {
public:
    __aicore__ inline MaskedScatter() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR mask, GM_ADDR updates, GM_ADDR y,
                                const MaskedScatterTilingData* t);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t dataNum);
    // 分支0: updates 为标量，所有 True 位置填同一个值
    __aicore__ inline void ComputeScalar(uint32_t offset, uint32_t dataNum);
    // 分支1: updates 为张量，按 True 顺序依次取值
    __aicore__ inline void ComputeTensor(uint32_t offset, uint32_t dataNum);
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t dataNum);

private:
    TPipe pipe;

    // 多核并行参数
    uint32_t coreId_;
    uint32_t coreNum_;

    // Tiling 分块参数
    uint32_t totalElements_;
    uint32_t updatesElements_;
    uint32_t coreDataNum_;
    uint32_t tileNum_;
    uint32_t tileSize_;
    uint32_t tailDataNum_;
    uint32_t tilingKey_;

    // 全局内存张量
    GlobalTensor<T>       xGm_;
    GlobalTensor<uint8_t> maskGm_;
    GlobalTensor<T>       updatesGm_;
    GlobalTensor<T>       yGm_;

    // 流水队列：输入
    TQue<TPosition::VECIN, BUFFER_NUM> xInQue_;
    TQue<TPosition::VECIN, BUFFER_NUM> maskInQue_;
    // 流水队列：输出
    TQue<TPosition::VECOUT, BUFFER_NUM> yOutQue_;
};

// ---------------------------------------------------------------
// Init：初始化阶段
// API: GetBlockIdx, GetBlockNum, SetGlobalBuffer, pipe.InitBuffer
// ---------------------------------------------------------------
template <typename T>
__aicore__ inline void MaskedScatter<T>::Init(
    GM_ADDR x, GM_ADDR mask, GM_ADDR updates, GM_ADDR y,
    const MaskedScatterTilingData* t)
{
    // 读取 Tiling 参数
    totalElements_   = t->totalElements;
    updatesElements_ = t->updatesElements;
    coreDataNum_     = t->coreDataNum;
    tileNum_         = t->tileNum;
    tileSize_        = t->tileSize;
    tailDataNum_     = t->tailDataNum;
    coreNum_         = t->coreNum;
    tilingKey_       = t->tilingKey;

    // 获取多核并行参数
    coreId_ = GetBlockIdx();
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");

    // 初始化全局内存张量
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    maskGm_.SetGlobalBuffer((__gm__ uint8_t*)mask);
    updatesGm_.SetGlobalBuffer((__gm__ T*)updates);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    // 计算 UB 内存分配大小（32 字节对齐）
    uint32_t xByteSize    = tileSize_ * sizeof(T);
    uint32_t maskByteSize = tileSize_ * sizeof(uint8_t);
    uint32_t xAllocSize    = (xByteSize    + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;
    uint32_t maskAllocSize = (maskByteSize + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;

    // 初始化流水队列，配置输入/输出队列
    pipe.InitBuffer(xInQue_,    BUFFER_NUM, xAllocSize);
    pipe.InitBuffer(maskInQue_, BUFFER_NUM, maskAllocSize);
    pipe.InitBuffer(yOutQue_,   BUFFER_NUM, xAllocSize);
}

// ---------------------------------------------------------------
// CopyIn：GM → UB 数据搬入
// API: AllocTensor, DataCopyPad, EnQue
// ---------------------------------------------------------------
template <typename T>
__aicore__ inline void MaskedScatter<T>::CopyIn(uint32_t offset, uint32_t dataNum)
{
    // AllocTensor：分配 UB 片上内存
    LocalTensor<T>       xLocal    = xInQue_.AllocTensor<T>();
    LocalTensor<uint8_t> maskLocal = maskInQue_.AllocTensor<uint8_t>();

    // DataCopyPad：将 x 和 mask 从 GM 搬运到 UB（带填充，保证 32 字节对齐）
    DataCopyExtParams xCopyParams{1, static_cast<uint32_t>(sizeof(T) * dataNum), 0, 0, 0};
    DataCopyPadExtParams<T> xPadParams{true, 0, 0, 0};
    DataCopyPad(xLocal, xGm_[offset], xCopyParams, xPadParams);

    DataCopyExtParams maskCopyParams{1, static_cast<uint32_t>(sizeof(uint8_t) * dataNum), 0, 0, 0};
    DataCopyPadExtParams<uint8_t> maskPadParams{true, 0, 0, 0};
    DataCopyPad(maskLocal, maskGm_[offset], maskCopyParams, maskPadParams);

    // EnQue：将数据压入输入流水队列
    xInQue_.EnQue(xLocal);
    maskInQue_.EnQue(maskLocal);
}

// ---------------------------------------------------------------
// ComputeScalar：分支0 - updates 为标量
// tilingkey=0: 所有 mask==True 的位置填同一个标量值
// API: DeQue, AllocTensor, GetValue, SetValue, FreeTensor, EnQue
// ---------------------------------------------------------------
template <typename T>
__aicore__ inline void MaskedScatter<T>::ComputeScalar(uint32_t offset, uint32_t dataNum)
{
    // DeQue：从输入队列取出待计算数据
    LocalTensor<T>       xLocal    = xInQue_.DeQue<T>();
    LocalTensor<uint8_t> maskLocal = maskInQue_.DeQue<uint8_t>();

    // AllocTensor：分配输出张量的 UB 内存
    LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();

    // 分支0: updates 为标量，读取第0个元素作为填充值
    T scalarVal = updatesGm_.GetValue(0);

    // 核心计算：mask==True 填标量值，mask==False 保持 x 值
    for (uint32_t i = 0; i < dataNum; i++) {
        if (maskLocal.GetValue(i) != 0) {
            // mask==True: 填入 updates 标量值
            yLocal.SetValue(i, scalarVal);
        } else {
            // mask==False: 保持原 x 值
            yLocal.SetValue(i, xLocal.GetValue(i));
        }
    }

    // FreeTensor：释放输入张量的 UB 内存
    xInQue_.FreeTensor(xLocal);
    maskInQue_.FreeTensor(maskLocal);

    // EnQue：将计算结果压入输出流水队列
    yOutQue_.EnQue(yLocal);
}

// ---------------------------------------------------------------
// ComputeTensor：分支1 - updates 为张量
// tilingkey=1: 按 mask 中 True 的顺序依次从 updates 取值
// API: DeQue, AllocTensor, GetValue, SetValue, FreeTensor, EnQue
// ---------------------------------------------------------------
template <typename T>
__aicore__ inline void MaskedScatter<T>::ComputeTensor(uint32_t offset, uint32_t dataNum)
{
    // DeQue：从输入队列取出待计算数据
    LocalTensor<T>       xLocal    = xInQue_.DeQue<T>();
    LocalTensor<uint8_t> maskLocal = maskInQue_.DeQue<uint8_t>();

    // AllocTensor：分配输出张量的 UB 内存
    LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();

    // 分支1: updates 为张量，按 mask 中 True 的顺序依次取值
    // updates 的全局索引由 coreId_、offset 和当前 tile 内 True 的累计数共同决定
    uint32_t gmOffset = coreId_ * coreDataNum_ + offset;

    for (uint32_t i = 0; i < dataNum; i++) {
        if (maskLocal.GetValue(i) != 0) {
            // mask==True: 从 updates 按顺序取值
            uint32_t updIdx = gmOffset + i;
            if (updIdx < updatesElements_) {
                yLocal.SetValue(i, updatesGm_.GetValue(updIdx));
            }
        } else {
            // mask==False: 保持原 x 值
            yLocal.SetValue(i, xLocal.GetValue(i));
        }
    }

    // FreeTensor：释放输入张量的 UB 内存
    xInQue_.FreeTensor(xLocal);
    maskInQue_.FreeTensor(maskLocal);

    // EnQue：将计算结果压入输出流水队列
    yOutQue_.EnQue(yLocal);
}

// ---------------------------------------------------------------
// CopyOut：UB → GM 数据搬出
// API: DeQue, DataCopy, FreeTensor
// ---------------------------------------------------------------
template <typename T>
__aicore__ inline void MaskedScatter<T>::CopyOut(uint32_t offset, uint32_t dataNum)
{
    // DeQue：从输出队列取出计算结果
    LocalTensor<T> yLocal = yOutQue_.DeQue<T>();

    // DataCopy：将结果从 UB 搬运到 GM 全局内存
    DataCopyExtParams yCopyParams{1, static_cast<uint32_t>(sizeof(T) * dataNum), 0, 0, 0};
    DataCopyPad(yGm_[offset], yLocal, yCopyParams);

    // FreeTensor：释放输出张量的 UB 内存
    yOutQue_.FreeTensor(yLocal);
}

// ---------------------------------------------------------------
// Process：核心循环（逐 Tile 处理，实现流水并行）
// 根据 tilingKey_ 选择分支0（标量）或分支1（张量）
// ---------------------------------------------------------------
template <typename T>
__aicore__ inline void MaskedScatter<T>::Process()
{
    // 多核任务均分：每个核心处理 coreDataNum_ 个元素
    uint32_t coreOffset = coreId_ * coreDataNum_;

    // 逐 Tile 循环处理
    for (uint32_t i = 0; i < tileNum_; i++) {
        // 设置当前 Tile 处理数据量（最后一轮使用尾块大小）
        uint32_t processDataNum = (i == tileNum_ - 1 && tailDataNum_ > 0)
                                  ? tailDataNum_ : tileSize_;
        uint32_t tileOffset = coreOffset + i * tileSize_;

        // 边界检查
        if (tileOffset >= totalElements_) break;
        if (tileOffset + processDataNum > totalElements_) {
            processDataNum = totalElements_ - tileOffset;
        }

        CopyIn(tileOffset, processDataNum);

        // 根据 tilingKey_ 选择分支
        if (tilingKey_ == TILING_KEY_SCALAR) {
            // 分支0: updates 为标量
            ComputeScalar(tileOffset, processDataNum);
        } else {
            // 分支1: updates 为张量
            ComputeTensor(tileOffset, processDataNum);
        }

        CopyOut(tileOffset, processDataNum);
    }
}

} // namespace NsMaskedScatter

#endif // MASKED_SCATTER_H
