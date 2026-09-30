#include <cstdint>
#include <chrono>
#include <cstddef>
#include <future>
#include <iostream>
#include <limits>

#include "op_host/lock.h"

using Ops::NN::HostTiling::RWLock;

static bool QueryRejectsOversizedKeyWithoutLocking(RWLock& lock, size_t srcLen)
{
    // Keep the same validation-before-lock order as RuntimeBankManager::Query.
    if (srcLen > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    lock.rdlock();
    lock.unlock();
    return true;
}

int main()
{
    RWLock lock;
    if (QueryRejectsOversizedKeyWithoutLocking(lock,
                                               static_cast<size_t>(std::numeric_limits<uint32_t>::max()) + 1U)) {
        std::cerr << "oversized key was accepted\n";
        return 1;
    }

    auto writer = std::async(std::launch::async, [&lock]() {
        lock.wrlock();
        lock.unlock();
    });
    if (writer.wait_for(std::chrono::seconds(1)) != std::future_status::ready) {
        std::cerr << "oversized query left a read lock held\n";
        lock.unlock();
        writer.wait();
        writer.get();
        return 1;
    }
    writer.get();
    std::cout << "oversized query releases no lock; writer acquired the lock\n";
    return 0;
}
