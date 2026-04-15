#include "masked_scatter.h"
#include "masked_scatter_tiling_data.h"

using namespace NsMaskedScatter;

// ============================================================================
// CANN Kernel Entry Points (CANN 8.5 Standalone Style)
// ============================================================================

// Main kernel entry (float32)
extern "C" __global__ __aicore__ void masked_scatter(
    __gm__ uint8_t* x,
    __gm__ uint8_t* mask,
    __gm__ uint8_t* updates,
    __gm__ uint8_t* y,
    __gm__ uint8_t* tiling,
    __gm__ uint8_t* /* workspace */)
{
    // Directly load tiling struct using temporary local struct
    MaskedScatterTilingData tile;
    __gm__ MaskedScatterTilingData* gmTile = (__gm__ MaskedScatterTilingData*)tiling;
    
    // Simple copy (AscendC allows this pattern for small structs)
    tile.totalElements = gmTile->totalElements;
    tile.updatesElements = gmTile->updatesElements;
    tile.coreDataNum = gmTile->coreDataNum;
    tile.tileNum = gmTile->tileNum;
    tile.tileSize = gmTile->tileSize;
    tile.tailDataNum = gmTile->tailDataNum;
    tile.coreNum = gmTile->coreNum;
    tile.tilingKey = gmTile->tilingKey;

    MaskedScatterOp<float> op;
    op.Init(x, mask, updates, y, &tile);
    op.Process();
}

// Float16 entry
extern "C" __global__ __aicore__ void masked_scatter_f16(
    __gm__ uint8_t* x,
    __gm__ uint8_t* mask,
    __gm__ uint8_t* updates,
    __gm__ uint8_t* y,
    __gm__ uint8_t* tiling,
    __gm__ uint8_t* /* workspace */)
{
    MaskedScatterTilingData tile;
    __gm__ MaskedScatterTilingData* gmTile = (__gm__ MaskedScatterTilingData*)tiling;
    tile.totalElements = gmTile->totalElements;
    tile.updatesElements = gmTile->updatesElements;
    tile.coreDataNum = gmTile->coreDataNum;
    tile.tileNum = gmTile->tileNum;
    tile.tileSize = gmTile->tileSize;
    tile.tailDataNum = gmTile->tailDataNum;
    tile.coreNum = gmTile->coreNum;
    tile.tilingKey = gmTile->tilingKey;

    MaskedScatterOp<half> op; // Use 'half'
    op.Init(x, mask, updates, y, &tile);
    op.Process();
}

// Int32 entry
extern "C" __global__ __aicore__ void masked_scatter_int32(
    __gm__ uint8_t* x,
    __gm__ uint8_t* mask,
    __gm__ uint8_t* updates,
    __gm__ uint8_t* y,
    __gm__ uint8_t* tiling,
    __gm__ uint8_t* /* workspace */)
{
    MaskedScatterTilingData tile;
    __gm__ MaskedScatterTilingData* gmTile = (__gm__ MaskedScatterTilingData*)tiling;
    tile.totalElements = gmTile->totalElements;
    tile.updatesElements = gmTile->updatesElements;
    tile.coreDataNum = gmTile->coreDataNum;
    tile.tileNum = gmTile->tileNum;
    tile.tileSize = gmTile->tileSize;
    tile.tailDataNum = gmTile->tailDataNum;
    tile.coreNum = gmTile->coreNum;
    tile.tilingKey = gmTile->tilingKey;

    MaskedScatterOp<int32_t> op;
    op.Init(x, mask, updates, y, &tile);
    op.Process();
}
