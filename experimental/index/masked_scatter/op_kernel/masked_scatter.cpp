/**
 * MaskedScatter AscendC Kernel Entry Points
 * Supports float32, float16, int32 data types
 */
#include "masked_scatter.h"
#include "masked_scatter_tiling_data.h"

using namespace NsMaskedScatter;

extern "C" __global__ __aicore__ void masked_scatter(
    __gm__ uint8_t* x,
    __gm__ uint8_t* mask,
    __gm__ uint8_t* updates,
    __gm__ uint8_t* y,
    __gm__ uint8_t* tiling)
{
    MaskedScatterTilingData tile;
    __gm__ MaskedScatterTilingData* gmTile = (__gm__ MaskedScatterTilingData*)tiling;
    tile.totalElements   = gmTile->totalElements;
    tile.updatesElements = gmTile->updatesElements;
    tile.coreDataNum     = gmTile->coreDataNum;
    tile.tileNum         = gmTile->tileNum;
    tile.tileSize        = gmTile->tileSize;
    tile.tailDataNum     = gmTile->tailDataNum;
    tile.coreNum         = gmTile->coreNum;
    tile.tilingKey       = gmTile->tilingKey;

    MaskedScatterOp<float> op;
    op.Init(x, mask, updates, y, &tile);
    op.Process();
}

extern "C" __global__ __aicore__ void masked_scatter_f16(
    __gm__ uint8_t* x,
    __gm__ uint8_t* mask,
    __gm__ uint8_t* updates,
    __gm__ uint8_t* y,
    __gm__ uint8_t* tiling)
{
    MaskedScatterTilingData tile;
    __gm__ MaskedScatterTilingData* gmTile = (__gm__ MaskedScatterTilingData*)tiling;
    tile.totalElements   = gmTile->totalElements;
    tile.updatesElements = gmTile->updatesElements;
    tile.coreDataNum     = gmTile->coreDataNum;
    tile.tileNum         = gmTile->tileNum;
    tile.tileSize        = gmTile->tileSize;
    tile.tailDataNum     = gmTile->tailDataNum;
    tile.coreNum         = gmTile->coreNum;
    tile.tilingKey       = gmTile->tilingKey;

    MaskedScatterOp<half> op;
    op.Init(x, mask, updates, y, &tile);
    op.Process();
}

extern "C" __global__ __aicore__ void masked_scatter_int32(
    __gm__ uint8_t* x,
    __gm__ uint8_t* mask,
    __gm__ uint8_t* updates,
    __gm__ uint8_t* y,
    __gm__ uint8_t* tiling)
{
    MaskedScatterTilingData tile;
    __gm__ MaskedScatterTilingData* gmTile = (__gm__ MaskedScatterTilingData*)tiling;
    tile.totalElements   = gmTile->totalElements;
    tile.updatesElements = gmTile->updatesElements;
    tile.coreDataNum     = gmTile->coreDataNum;
    tile.tileNum         = gmTile->tileNum;
    tile.tileSize        = gmTile->tileSize;
    tile.tailDataNum     = gmTile->tailDataNum;
    tile.coreNum         = gmTile->coreNum;
    tile.tilingKey       = gmTile->tilingKey;

    MaskedScatterOp<int32_t> op;
    op.Init(x, mask, updates, y, &tile);
    op.Process();
}
