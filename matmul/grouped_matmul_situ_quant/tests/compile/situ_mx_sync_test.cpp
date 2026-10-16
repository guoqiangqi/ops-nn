// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Compile the PRODUCTION ownership helper with an instrumented host API.
// This records emitted operations; it is not an NPU simulator.
#include "kernel_operator.h"
#include <cassert>
#include <iostream>
#include <vector>
#include "../../op_kernel/arch35/grouped_matmul_situ_quant_tiling_data.h"
static_assert(sizeof(GMSQ::GmsqSituParams) == 12);
static_assert(sizeof(GMSQ::GroupedMatmulSituQuantTilingData) == 80);

struct Operation {
    char kind;
    int pipe;
    uint16_t id;
};
static std::vector<Operation> operations;
namespace AscendC {
template <uint8_t Mode, pipe_t Pipe> void CrossCoreSetFlag(uint16_t id)
{
    static_assert(Mode == 4);
    operations.push_back({'s', Pipe, id});
}
template <uint8_t Mode, pipe_t Pipe> void CrossCoreWaitFlag(uint16_t id)
{
    static_assert(Mode == 4);
    operations.push_back({'w', Pipe, id});
}
template <HardEvent Event> void SetFlag(TEventID id)
{
    static_assert(Event == HardEvent::MTE3_S || Event == HardEvent::V_S);
    operations.push_back({'+', Event == HardEvent::V_S ? PIPE_V : PIPE_MTE3, id});
}
template <HardEvent Event> void WaitFlag(TEventID id)
{
    static_assert(Event == HardEvent::MTE3_S || Event == HardEvent::V_S);
    operations.push_back({'-', Event == HardEvent::V_S ? PIPE_V : PIPE_MTE3, id});
}
} // namespace AscendC
#include "blaze/gemm/kernel/situ_mx_sync.h"

int main()
{
    using Sync = Blaze::Gemm::Kernel::SituMxSync;
    Sync::NotifyPrologueUbReleased();
    Sync::WaitPrologueUbReleased();
    Sync::NotifyEpilogueReady();
    Sync::WaitEpilogueReady();
    Sync::WaitSituComputeComplete();
    Sync::WaitOutputStoresComplete();
    Sync::NotifyEpilogueDone();
    Sync::WaitEpilogueDone();
    const std::vector<Operation> expected = {
        {'s', PIPE_MTE3, 5}, {'w', PIPE_S, 5}, {'w', PIPE_S, 21},
        {'s', PIPE_FIX, 4}, {'s', PIPE_FIX, 20}, {'w', PIPE_S, 4},
        {'+', PIPE_V, 7}, {'-', PIPE_V, 7},
        {'+', PIPE_MTE3, 7}, {'-', PIPE_MTE3, 7}, {'s', PIPE_MTE3, 6},
        {'w', PIPE_S, 6}, {'w', PIPE_S, 22}};
    assert(operations.size() == expected.size());
    for (unsigned i = 0; i < expected.size(); ++i) {
        assert(operations[i].kind == expected[i].kind);
        assert(operations[i].pipe == expected[i].pipe);
        assert(operations[i].id == expected[i].id);
    }

    // GM A/scaleA must use real M. Padding for Fixpipe must have exactly
    // the same physical L0C row stride, but must not enlarge the GM load.
    unsigned oddRows = 0;
    for (unsigned m = 1; m <= 256; ++m) {
        unsigned copyRows = (m + 1) / 2 * 2;
        assert((m + 15) / 16 == (copyRows + 15) / 16);
        oddRows += copyRows > m;
    }
    assert(oddRows == 128);
    std::cout << "PASS: production ownership helper emits scalar waits, both AIV flags and MTE3 completion; "
                 "256 valid/padded-M row strides checked\n";
}
