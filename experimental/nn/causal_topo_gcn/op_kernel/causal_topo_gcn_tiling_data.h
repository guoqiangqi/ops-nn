#ifndef CAUSAL_TOPO_GCN_TILING_DATA_H
#define CAUSAL_TOPO_GCN_TILING_DATA_H
#include <cstdint>
struct CausalTopoGcnTilingData {
    // 【TODO: 需要你修改】填入你的 Tiling 切分数据结构
    uint32_t num_nodes;
    uint32_t num_edges;
    uint32_t in_channels;
    uint32_t out_channels;
    uint32_t totalLength;
    uint32_t workspaceSize;
};
#endif
